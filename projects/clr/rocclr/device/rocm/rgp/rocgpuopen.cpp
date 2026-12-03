/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "device/rocm/rgp/rocgpuopen.hpp"
#include "device/rocm/rocdevice.hpp"
#include "device/rocm/rocvirtual.hpp"
#include "device/rocm/rockernel.hpp"

#ifdef ROC_GPUOPEN

#include "devDriverServer.h"
#include "protocols/driverControlServer.h"
#include "protocols/rgpServer.h"
#include "protocols/rgpProtocol.h"
#include "ddRpcServer.h"
#include "device/rocm/roccounters.hpp"
#include "device/rocm/rocblit.hpp"
#include "device/rocm/rgp/roctracesession.hpp"
#include "device/rocm/rgp/rocubertracesvc.hpp"
#include "device/rocm/rgp/rocdriverutils.hpp"
#include "utils/flags.hpp"  // amd::IS_HIP
#include "hsa_ven_amd_aqlprofile.h"

#include <elfio/elf_types.hpp>  // Elf64_Ehdr/Shdr/Sym + ELF constants (amd::ELFIO namespace)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>   // _aligned_malloc / _aligned_free
#include <windows.h>  // QueryPerformanceCounter
#endif

// RGP file format structs — mirror of pal/shared/inc/sqtt_file_format.h.
// Kept inline to avoid a PAL header dependency in the ROC build.
namespace RgpFile {

#define SQTT_FILE_MAGIC_NUMBER         0x50303042u
#define RGP_FILE_FORMAT_SPEC_MAJOR_VER 1
#define RGP_FILE_FORMAT_SPEC_MINOR_VER 6

struct ChunkVersionNumbers { uint16_t major, minor; };

// Chunk type enum (values must match the spec — RGP tool uses them verbatim).
enum ChunkType : uint8_t {
  kAsicInfo          = 0,
  kSqttDesc          = 1,
  kSqttData          = 2,
  kApiInfo           = 3,
  kReserved          = 4,
  kQueueEventTimings = 5,
  kClockCalibration  = 6,
  kCpuInfo           = 7,
};

// Per-chunk version table (matches RgpChunkVersionNumberLookup in sqtt_file_format.h).
static constexpr ChunkVersionNumbers kChunkVersion[] = {
  {0, 6}, // kAsicInfo
  {0, 2}, // kSqttDesc
  {0, 0}, // kSqttData
  {0, 2}, // kApiInfo
  {0, 0}, // kReserved
  {1, 1}, // kQueueEventTimings
  {0, 0}, // kClockCalibration
  {0, 0}, // kCpuInfo
};

struct ChunkIdentifier {
  uint32_t chunkType  :  8;
  uint32_t chunkIndex :  8;
  uint32_t reserved   : 16;
};

struct ChunkHeader {
  ChunkIdentifier chunkIdentifier;
  uint16_t        minorVersion;
  uint16_t        majorVersion;
  int32_t         sizeInBytes;
  int32_t         padding;
};

static ChunkHeader MakeChunkHeader(ChunkType type, int index, int32_t sizeInBytes) {
  ChunkHeader h = {};
  h.chunkIdentifier.chunkType  = static_cast<uint32_t>(type);
  h.chunkIdentifier.chunkIndex = static_cast<uint32_t>(index);
  h.majorVersion               = kChunkVersion[type].major;
  h.minorVersion               = kChunkVersion[type].minor;
  h.sizeInBytes                = sizeInBytes;
  return h;
}

struct FileHeaderFlags {
  union {
    struct { int32_t isSemaphoreQueueTimingETW : 1; int32_t noQueueSemaphoreTimeStamps : 1; int32_t reserved : 30; };
    uint32_t value;
  };
};

struct FileHeader {
  uint32_t        magicNumber;
  uint32_t        versionMajor;
  uint32_t        versionMinor;
  FileHeaderFlags flags;
  int32_t         chunkOffset;
  int32_t         second, minute, hour, dayInMonth, month, year, dayInWeek, dayInYear, isDaylightSavings;
};

struct CpuInfo {
  ChunkHeader header;
  uint32_t    vendorId[4];
  uint32_t    processorBrand[12];
  uint32_t    reserved[2];
  uint64_t    cpuTimestampFrequency;
  uint32_t    clockSpeed;
  uint32_t    numLogicalCores;
  uint32_t    numPhysicalCores;
  uint32_t    systemRamSize;
};

enum GpuType  : uint32_t { kGpuUnknown = 0, kGpuIntegrated = 1, kGpuDiscrete = 2, kGpuVirtual = 3 };
// SqttMemoryType values (sparse, from pal/shared/inc/sqtt_file_format.h).  Note these differ
// from the RDF chunk's dense TraceMemoryType — see MemKindToTraceMemType below.
enum MemType  : uint32_t { kMemUnknown = 0, kMemDdr5 = 0x5, kMemHbm = 0x20, kMemHbm2 = 0x21,
                           kMemHbm3 = 0x22, kMemHbm3e = 0x23, kMemGddr6 = 0x13,
                           kMemLpddr5 = 0x31 };
enum GfxIpLevel : uint32_t {
  kGfxNone  = 0x0, kGfx10_1 = 0x7, kGfx10_3 = 0x9,
  kGfx11_0  = 0xC, kGfx11_5 = 0xD, kGfx12   = 0x10,
};
enum SqttVersion : uint32_t {
  kSqttNone = 0x0, kSqtt3_0 = 0x7, kSqtt3_2 = 0xB, kSqtt3_3 = 0xC,
};

static constexpr uint32_t kGpuNameMaxSize           = 256;
static constexpr uint32_t kMaxNumSE                 = 32;
static constexpr uint32_t kSaPerSE                  = 2;
static constexpr uint32_t kActivePixelPackerDwords   = 4;

struct AsicInfo {
  ChunkHeader header;
  uint64_t    flags;
  uint64_t    traceShaderCoreClock;
  uint64_t    traceMemoryClock;
  int32_t     deviceId;
  int32_t     deviceRevisionId;
  int32_t     vgprsPerSimd;
  int32_t     sgprsPerSimd;
  int32_t     shaderEngines;
  int32_t     computeUnitPerShaderEngine;
  int32_t     simdPerComputeUnit;
  int32_t     wavefrontsPerSimd;
  int32_t     minimumVgprAlloc;
  int32_t     vgprAllocGranularity;
  int32_t     minimumSgprAlloc;
  int32_t     sgprAllocGranularity;
  int32_t     hardwareContexts;
  GpuType     gpuType;
  GfxIpLevel  gfxIpLevel;
  int32_t     gpuIndex;
  int32_t     gdsSize;
  int32_t     gdsPerShaderEngine;
  int32_t     ceRamSize;
  int32_t     ceRamSizeGraphics;
  int32_t     ceRamSizeCompute;
  int32_t     maxNumberOfDedicatedCus;
  int64_t     vramSize;
  int32_t     vramBusWidth;
  int32_t     l2CacheSize;
  int32_t     l1CacheSize;
  int32_t     ldsSize;
  char        gpuName[kGpuNameMaxSize];
  float       aluPerClock;
  float       texturePerClock;
  float       primsPerClock;
  float       pixelsPerClock;
  uint64_t    gpuTimestampFrequency;
  uint64_t    maxShaderCoreClock;
  uint64_t    maxMemoryClock;
  uint32_t    memoryOpsPerClock;
  MemType     memoryChipType;
  uint32_t    ldsGranularity;
  uint16_t    cuMask[kMaxNumSE][kSaPerSE];
  char        reserved1[128];
  uint32_t    activePixelPackerMask[kActivePixelPackerDwords];
  char        reserved2[16];
  uint32_t    gl1CacheSize;
  uint32_t    instructionCacheSize;
  uint32_t    scalarCacheSize;
  uint32_t    mallCacheSize;
};

enum ApiType : uint32_t { kApiDx12 = 0, kApiVulkan = 1, kApiGeneric = 2, kApiOpenCl = 3, kApiHip = 5 };
enum ProfilingMode : uint32_t { kProfilingModePresent = 0, kProfilingModeUserMarkers = 1,
                                kProfilingModeIndex = 2, kProfilingModeTag = 3 };
enum InstructionTraceMode : uint32_t { kInstrTraceDisabled = 0, kInstrTraceFullFrame = 1, kInstrTraceApiPso = 2 };

struct ApiInfo {
  ChunkHeader header;
  ApiType     apiType;
  uint16_t    versionMajor;
  uint16_t    versionMinor;
  ProfilingMode        profilingMode;
  uint32_t             reserved;
  uint8_t              profilingModeData[512];  // SqttProfilingModeData — zero-filled is fine for dispatch mode
  InstructionTraceMode instructionTraceMode;
  uint32_t             reserved2;
  uint64_t             instructionTraceData;   // SqttInstructionTraceData — zero = disabled
};

struct SqttDesc {
  ChunkHeader  header;
  int32_t      shaderEngineIndex;
  SqttVersion  sqttVersion;
  int16_t      instrumentationSpecVersion;
  int16_t      instrumentationApiVersion;
  int32_t      computeUnitIndex;
};

struct SqttData {
  ChunkHeader header;
  int32_t     offset;  // byte offset from start of file to the raw SQTT bytes
  int32_t     size;    // byte count of raw SQTT data
};

// Queue event timings chunk — written with zero records for the HIP compute path
// (which has no queue semaphore timestamps).  The file header flag
// noQueueSemaphoreTimeStamps=1 signals this to the loader, but the chunk itself
// is still mandatory per RgpFileIsChunkNecessaryForLoading().
struct QueueEventTimings {
  ChunkHeader header;
  uint32_t    queueInfoTableRecordCount;  // number of SqttQueueInfoRecord entries (0)
  uint32_t    queueInfoTableSize;         // byte size of info records (0)
  uint32_t    queueEventTableRecordCount; // number of SqttQueueEventRecord entries (0)
  uint32_t    queueEventTableSize;        // byte size of event records (0)
};

// Clock calibration chunk — provides a CPU/GPU timestamp pair so RGP can correlate
// the two clock domains.  For the HIP legacy path we supply a real CPU timestamp
// (HSA_SYSTEM_INFO_TIMESTAMP, in the same clock domain as the trace) and leave
// the GPU timestamp at 0 (timeline correlation is best-effort for compute).
struct ClockCalibration {
  ChunkHeader header;
  uint64_t    cpuTimestamp;
  uint64_t    gpuTimestamp;
  uint64_t    reserved;
};

// Map gfx major.minor.stepping → SqttGfxIpLevel and SqttVersion.
static GfxIpLevel GfxVerToIpLevel(uint32_t maj, uint32_t min) {
  if (maj == 10 && min == 1) return kGfx10_1;
  if (maj == 10 && min == 3) return kGfx10_3;
  if (maj == 11 && min == 0) return kGfx11_0;
  if (maj == 11 && min == 5) return kGfx11_5;
  if (maj == 12)             return kGfx12;
  return kGfxNone;
}
static SqttVersion GfxVerToSqttVersion(uint32_t maj, uint32_t min) {
  if (maj == 10)             return kSqtt3_0;
  if (maj == 11)             return kSqtt3_2;
  if (maj == 12)             return kSqtt3_3;
  return kSqttNone;
}

// Backend-neutral memory technology.  The legacy SQTT chunk and the RDF chunk number these
// differently, so each call site maps this through one of the two helpers below.
enum MemKind : uint32_t {
  kKindUnknown = 0, kKindGddr6, kKindHbm2, kKindHbm3, kKindDdr5, kKindLpddr5
};

// ASIC constants RGP needs that no HSA/KFD query exposes.  PAL is in the same position and
// hardcodes them per-GFXIP in InitializeGpuChipProperties (gfx9Device.cpp:5751-5764,
// gfx12Device.cpp:212-221), so mirror those values here rather than invent our own.
struct AsicConstants {
  uint32_t vectorL1CacheSizePerCu;  // bytes; the TCP, shown by RGP as "L0 vector cache" on RDNA
  uint32_t gl1CacheSizePerSa;       // bytes; 0 = unknown
  uint32_t instCacheSizePerCu;      // bytes; 0 = unknown
  uint32_t scalarCacheSizePerCu;    // bytes; 0 = unknown
  uint32_t minSgprAlloc;            // SGPRs; 0 = unknown
  uint32_t sgprAllocGranularity;    // SGPRs; 0 = unknown
  uint32_t hardwareContexts;        // 0 = unknown
  MemKind  memKind;
  uint32_t memoryOpsPerClock;       // 0 = unknown; RGP then hides the bandwidth and type rows
};

// memOpsPerClock values come from PAL's MemoryOpsPerClockTable (pal/src/core/device.cpp:63-82).
static uint32_t MemKindToOpsPerClock(MemKind kind) {
  switch (kind) {
    case kKindGddr6:  return 16;
    case kKindHbm2:   return 2;
    case kKindHbm3:   return 2;
    case kKindDdr5:   return 4;
    case kKindLpddr5: return 8;
    default:          return 0;
  }
}

static AsicConstants GfxVerToAsicConstants(uint32_t maj, uint32_t min, bool is_apu) {
  AsicConstants c = {};
  // INST_CACHE_BANK_SIZE_KBYTES * INST_NUM_BANKS and DATA_CACHE_BANK_SIZE_KBYTES * DATA_NUM_BANKS.
  // gfx9 and gfx12 agree on all three, so this holds for every GFXIP we support.
  //
  // vectorL1 is the TCP and must come from here, NOT from HSA_AGENT_INFO_CACHE_SIZE[0]: KFD
  // reports 32 KiB as the node's level-1 cache on gfx12, which is a different quantity from
  // PAL's tcpSizeInBytes (16 KiB, gfx12Device.cpp:217 — and unlike gl1c/inst/scalar it is never
  // overridden by the Windows KMD).  Using the KFD number puts 32 KB in RGP's "L0 vector cache
  // size per compute unit" row where PAL shows 16 KB.
  if (maj >= 9 && maj <= 12) {
    c.vectorL1CacheSizePerCu = 16u * 1024u;
    c.instCacheSizePerCu     = 32u * 1024u;
    c.scalarCacheSizePerCu   = 16u * 1024u;
    c.hardwareContexts       = 8;   // gfx9Device.cpp:6019 and gfx12Device.cpp:368
  }
  // GL1 (TCC-side L1) per shader array.  gfx10 = 128 KiB (gfx9Device.cpp:5920), gfx11 and
  // gfx12 = 256 KiB.  Note gfx12Device.cpp:220 statically sets 0 with the comment "Navi4x do
  // not have GL1 cache", but that default is overridden on every real OS by the KMD —
  // wddmDevice.cpp:8238 (hwFeatures2.Gl1cPerSa) and amdgpuDevice.cpp:1706 — and a PAL capture
  // on gfx1201 reports 256 KiB.  RGP independently agrees: it substitutes 256 KiB for a zero
  // on gfx11+ (rgp_data_asic_parameters.cpp:83-101).  So follow the hardware, not the default.
  if (maj == 10)                 { c.gl1CacheSizePerSa = 128u * 1024u; }
  else if (maj == 11 || maj == 12) { c.gl1CacheSizePerSa = 256u * 1024u; }
  // Gfx10NumSgprsPerWave (gfx9Chip.h:135).  PAL only sets these on gfx10+ (gfx9Device.cpp:5913,
  // :5979 and gfx12Device.cpp:341-342); true gfx9 leaves them unset, so leave them 0 there too.
  if (maj >= 10 && maj <= 12) {
    c.sgprAllocGranularity = 128;
    c.minSgprAlloc         = c.sgprAllocGranularity;
  }
  // No HSA, KFD or thunk attribute reports the DRAM technology, so infer it from the GFXIP the
  // way PAL's per-OS TranslateMemoryType() effectively does.  Unknown parts stay at 0, which
  // makes RGP hide the affected rows rather than display a wrong number.
  if (is_apu) {
    c.memKind = kKindDdr5;
  } else if (maj >= 10 && maj <= 12) {
    c.memKind = kKindGddr6;   // Navi2x/3x/4x discrete
  } else if (maj == 9) {
    c.memKind = (min == 4) ? kKindHbm3 : kKindHbm2;  // gfx9.4 = MI300
  }
  c.memoryOpsPerClock = MemKindToOpsPerClock(c.memKind);
  return c;
}

// SqttMemoryType, for the legacy .rgp chunk.
static MemType MemKindToSqttMemType(MemKind kind) {
  switch (kind) {
    case kKindGddr6:  return kMemGddr6;
    case kKindHbm2:   return kMemHbm2;
    case kKindHbm3:   return kMemHbm3;
    case kKindDdr5:   return kMemDdr5;
    case kKindLpddr5: return kMemLpddr5;
    default:          return kMemUnknown;
  }
}

// The DevDriver GPU identifier carried by every RDF trace chunk: function | device<<8 |
// bus<<16 (union PciId, pal/inc/core/palPlatform.h:80).  This is NOT the PCI device id — that
// has its own separate field in AsicInfo.  RGP ties the chunks of a trace together by this
// value, so every chunk must report the same thing PAL would.
static uint32_t MakeDevDriverPciId(const amd::device::Info& info) {
  return ((info.deviceTopology_.pcie.function & 0xFFu)      ) |
         ((info.deviceTopology_.pcie.device   & 0xFFu) <<  8) |
         ((info.deviceTopology_.pcie.bus      & 0xFFu) << 16);
}

// PCI revision ID — RGP renders it as the low byte of "Device ID (and revision)", so a Navi48
// shows 7550C0 rather than 755000.  HSA cannot supply it: HSA_AMD_AGENT_INFO_ASIC_REVISION is a
// 4-bit KFD capability field (hsakmttypes.h) that structurally cannot hold a value like 0xC0,
// and rocdevice.cpp never fills device::Info::pcieRevisionId_ on the ROCr path (only the PAL
// backend does, paldevice.cpp).  Ask the OS instead.  Returns 0 if unavailable, which leaves
// the chunk exactly as it was before.
static uint32_t QueryPciRevisionId(uint32_t domain, uint32_t bus, uint32_t dev, uint32_t fn,
                                   uint32_t device_id) {
  constexpr uint32_t kAmdPciVendorId = 0x1002;
#if defined(_WIN32)
  (void)domain; (void)bus; (void)dev; (void)fn;
  // Device instance keys are named "VEN_1002&DEV_7550&SUBSYS_88111EAE&REV_C0".  Matching on
  // vendor+device is enough: two boards sharing a PCI device ID also share its revision, so
  // the BDF is not needed to disambiguate them.
  HKEY key = nullptr;
  if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Enum\\PCI", 0, KEY_READ,
                    &key) != ERROR_SUCCESS) {
    return 0;
  }
  char prefix[32] = {};
  snprintf(prefix, sizeof(prefix), "VEN_%04X&DEV_%04X", kAmdPciVendorId, device_id);
  const size_t prefix_len = strlen(prefix);
  uint32_t rev = 0;
  for (DWORD i = 0; rev == 0; ++i) {
    char name[256];
    DWORD len = sizeof(name);
    if (RegEnumKeyExA(key, i, name, &len, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) {
      break;  // ERROR_NO_MORE_ITEMS
    }
    if (_strnicmp(name, prefix, prefix_len) != 0) continue;
    const char* tag = strstr(name, "&REV_");
    if (tag != nullptr) rev = static_cast<uint32_t>(strtoul(tag + 5, nullptr, 16));
  }
  RegCloseKey(key);
  return rev;
#else
  (void)device_id;
  char path[80] = {};
  snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/revision",
           domain, bus, dev, fn);
  FILE* f = fopen(path, "r");
  if (f == nullptr) return 0;
  unsigned rev = 0;
  const int n = fscanf(f, "%x", &rev);  // the file holds e.g. "0xc0"
  fclose(f);
  return (n == 1) ? static_cast<uint32_t>(rev) : 0u;
#endif
}

// TraceMemoryType, for the RDF chunk (dense; see pal/src/gpuUtil/asicInfoTraceSource.h:54-73).
static uint32_t MemKindToTraceMemType(MemKind kind) {
  switch (kind) {
    case kKindGddr6:  return 9;
    case kKindHbm2:   return 11;
    case kKindHbm3:   return 12;
    case kKindDdr5:   return 5;
    case kKindLpddr5: return 14;
    default:          return 0;
  }
}

} // namespace RgpFile

// PM4 packet encoding constants (from soc15d.h / GFX9+ architecture spec)
namespace {

// PM4 Type-3 header encoding: type=3, opcode in bits[8:15], count in bits[16:29].
// 'count' is the number of body DWORDs minus 1 (i.e. total_dwords - 2).
constexpr uint32_t kPm4Type3Shift        = 30;
constexpr uint32_t kPm4OpcodeShift       = 8;
constexpr uint32_t kPm4CountShift        = 16;
constexpr uint32_t kPacket3Nop           = 0x10;  // IT_NOP opcode
constexpr uint32_t kPacket3Indirect      = 0x3F;  // IT_INDIRECT_BUFFER opcode
constexpr uint32_t kPacket3EventWrite    = 0x46;  // IT_EVENT_WRITE opcode
constexpr uint32_t kPacket3SetUconfigReg = 0x79;  // IT_SET_UCONFIG_REG opcode

// SET_UCONFIG_REG payload target.  PAL never spells the relative offset out; it passes the
// absolute register down and subtracts the base inside the packet builder
// (gfx12CmdUtil.cpp:520), so keep both halves visible here rather than the difference alone.
// Both are unchanged from gfx9 through gfx13 — see PAL gfx{9_plus,12,13}_merged_offset.h
// (USERDATA_0..7 at 0xC340..0xC347) and gfx{9_plus,12,13}_merged_enum.h.
constexpr uint32_t kUconfigSpaceStart        = 0xC000;
constexpr uint32_t kSqThreadTraceUserdata2   = 0xC342;
constexpr uint32_t kUserdataReg2Offset       = kSqThreadTraceUserdata2 - kUconfigSpaceStart;
// EVENT_WRITE payload: event_type[5:0] = THREAD_TRACE_MARKER, with
// event_index[11:8] = event_index__mec_event_write__other (0).
constexpr uint32_t kVgtEventThreadTraceMarker = 0x35;

inline uint32_t Pm4Header(uint32_t opcode, uint32_t body_dwords) {
  // count field = total_dwords - 2 = body_dwords - 1
  return (3u << kPm4Type3Shift) | (opcode << kPm4OpcodeShift) |
         ((body_dwords - 1) << kPm4CountShift);
}

// FNV-1a 64-bit hash — used in AddElfBinary() as a stable, dependency-free alternative to
// DevDriver::MetroHash::MetroHash64().  Produces the same role: a content-derived handle used
// for PSO/ELF correlation in the RGP trace stream.
inline uint64_t Fnv1a64(const void* data, size_t size) {
  constexpr uint64_t kFnvBasis = 0xcbf29ce484222325ull;
  constexpr uint64_t kFnvPrime = 0x100000001b3ull;
  uint64_t hash = kFnvBasis;
  const auto* bytes = reinterpret_cast<const uint8_t*>(data);
  for (size_t i = 0; i < size; ++i) {
    hash ^= static_cast<uint64_t>(bytes[i]);
    hash *= kFnvPrime;
  }
  return hash;
}

// Returns a monotonic timestamp in the same units as HSA_SYSTEM_INFO_TIMESTAMP.
// On Windows, HSA's ReadSystemClock() is unimplemented (aborts), so we use
// QueryPerformanceCounter directly — it is the same underlying clock.
inline uint64_t GetSystemTimestamp() {
#if defined(_WIN32)
  LARGE_INTEGER counter;
  QueryPerformanceCounter(&counter);
  return static_cast<uint64_t>(counter.QuadPart);
#else
  uint64_t ts = 0;
  Hsa::system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &ts);
  return ts;
#endif
}

// Number of slots in the marker IB ring buffer.  Each WriteMarker call uses the next slot
// (wrapping), so up to kMarkerRingSize submissions can be in-flight before a slot is reused.
// dispatchCounterAqlPacket(blocking=true) serialises callers, so in practice only one slot
// is ever in-flight; the ring provides safety margin against future non-blocking use.
constexpr uint32_t kMarkerRingSize = 16384;

// Marker payload dwords carried by one ring slot, i.e. by one AQL submit.
//
// RGP markers are unbounded — the kernel-name UserEvent grows with the mangled symbol, up to
// RgpSqttMaxUserEventStringLengthInDwords.
// A command chunk is one ring slot, so WriteMarker splits a long marker across consecutive
// slots instead of truncating it.
constexpr size_t kMarkerPayloadDwordsPerSlot = 12;
static_assert(kMarkerPayloadDwordsPerSlot % 2 == 0, "Chunk must end on a USERDATA_2/3 pair");

// A slot holds the *expanded* PM4, not the raw marker bytes.  WriteMarker turns an N-dword
// payload into ceil(N/2) SET_UCONFIG_REG packets — 4 dwords per full pair, 3 for an odd
// trailing dword — so a chunk costs 2N + ceil(N/2) dwords.  Sizing the slot by the raw
// payload instead would let any marker past 4 dwords run off the end of its slot.
constexpr size_t kMaxMarkerPm4Dwords =
    2 * kMarkerPayloadDwordsPerSlot + (kMarkerPayloadDwordsPerSlot + 1) / 2;
constexpr size_t kMarkerSlotBytes = kMaxMarkerPm4Dwords * sizeof(uint32_t);

// cbID is a 20-bit field in RgpSqttMarkerCbStart/CbEnd/BindPipeline/Event, and RGP masks it
// to 20 bits when parsing the CbStart marker, so the id must stay inside that width to
// survive the round trip into QueueEvent.sqttCmdBufId matching.
constexpr uint32_t kCbIdMask = 0xFFFFFu;

// ROCm-compatible allocator callbacks for DevDriverServer.
// Delegates directly to the global CRT heap; DevDriver manages its own lifetimes.
void* DevDriverAlloc(void* /*pUserdata*/, size_t size, size_t alignment, bool zero) {
#if defined(_WIN32)
  void* ptr = _aligned_malloc(size, alignment);
#else
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, size) != 0) {
    ptr = nullptr;
  }
#endif
  if (ptr != nullptr && zero) {
    memset(ptr, 0, size);
  }
  return ptr;
}

void DevDriverFree(void* /*pUserdata*/, void* pMemory) {
#if defined(_WIN32)
  _aligned_free(pMemory);
#else
  free(pMemory);
#endif
}

}  // namespace

namespace amd::roc {

// ================================================================================================
RocUberTraceCaptureMgr::RocUberTraceCaptureMgr(Device* device)
    : device_(device),
      dev_driver_server_(nullptr),
      rgp_server_(nullptr),
      roc_trace_session_(nullptr),
      uber_trace_svc_(nullptr),
      driver_utils_svc_(nullptr),
      rpc_server_(DD_API_INVALID_HANDLE),
      global_disp_count_(1),  // Must start from 1 per RGP spec
      current_event_id_(0),
      cmd_buf_id_(1),  // 0 is reserved as "no command buffer" in the 20-bit cbID field
      current_cmd_buf_id_(1),
      user_event_(nullptr),
      trace_running_(false),
      sqtt_api_({}),
      sqtt_profile_({}),
      sqtt_start_packet_({}),
      sqtt_stop_packet_({}),
      sqtt_read_packet_({}),
      sqtt_cmd_buf_(nullptr),
      sqtt_cmd_buf_size_(0),
      sqtt_output_(nullptr),
      sqtt_output_size_(0),
      marker_cmd_buf_(nullptr),
      marker_buf_idx_(0),
      prep_disp_count_(0),
      num_prep_frames_(2),
      sqtt_se_mask_(0),
      sqtt_memory_limit_mb_(0),
      sqtt_instruction_tokens_(false),
      sqtt_capture_code_objects_(true),
      capture_start_index_(0),
      capture_stop_index_(0),
      capture_index_mode_(false),
      sqtt_state_(SqttState::Idle),
      trace_gpu_(nullptr),
      pending_abort_(false) {}

// ================================================================================================
RocUberTraceCaptureMgr::~RocUberTraceCaptureMgr() { Destroy(); }

// ================================================================================================
// Factory: creates and initialises the UberTrace capture manager for the ROCm device path.
RocUberTraceCaptureMgr* RocUberTraceCaptureMgr::Create(Device* device) {
  RocUberTraceCaptureMgr* mgr = new RocUberTraceCaptureMgr(device);

  if (mgr != nullptr && !mgr->Init()) {
    delete mgr;
    mgr = nullptr;
  }

  return mgr;
}

// ================================================================================================
bool RocUberTraceCaptureMgr::Init() {
  // Build the allocator callback using the ROCm-specific heap delegates defined above.
  DevDriver::AllocCb allocCb = {};
  allocCb.pUserdata = nullptr;
  allocCb.pfnAlloc  = DevDriverAlloc;
  allocCb.pfnFree   = DevDriverFree;

  // Configure the server: compute driver component, local named-pipe transport,
  // DriverControl + RGP + Event protocol servers enabled.
  DevDriver::ServerCreateInfo createInfo = {};
  createInfo.componentType     = DevDriver::Component::Driver;
  createInfo.createUpdateThread = true;
  // Use the same session name strings as PAL's GetClientApiStr() so that RGP/RDP
  // tools can identify the driver on the DevDriver bus.
  const char* clientDesc = amd::IS_HIP ? "AMD HIP Driver" : "AMD OpenCL Driver";
  strncpy(createInfo.clientDescription, clientDesc,
          sizeof(createInfo.clientDescription) - 1);

  // Mirror PAL's Platform::EarlyInitDevDriver(): default to the named-pipe transport.
  // kMessageBus (UWP/KMD message bus) is only used by PAL when DD_ENABLE_UWP_TRANSPORT
  // is defined and the named-pipe connection is unavailable — not applicable here.
  DevDriver::HostInfo hostInfo = DevDriver::kDefaultNamedPipe;

  // Bail early if no developer-tools host is listening, matching PAL's
  // IsConnectionAvailable() check before allocating the server.
  if (!DevDriver::DevDriverServer::IsConnectionAvailable(hostInfo)) {
    return false;
  }

  createInfo.connectionInfo = hostInfo;
  createInfo.servers.driverControl = 1;
  createInfo.servers.rgp           = 1;

  dev_driver_server_ = new DevDriver::DevDriverServer(allocCb, createInfo);
  if (dev_driver_server_ == nullptr) {
    return false;
  }

  if (dev_driver_server_->Initialize() != DevDriver::Result::Success) {
    delete dev_driver_server_;
    dev_driver_server_ = nullptr;
    return false;
  }

  // Mirror PAL's EarlyInitDevDriver(): verify a tool with DeveloperModeEnabled is present
  // on the bus before proceeding.  Without this, we race ahead of the tool and
  // StartEarlyDeviceInit() fires before the tool has sent EnableProfilingRequest.
  // If no tool is found, tear down and return false — same as PAL's early-exit path.
  {
    DevDriver::IMsgChannel* pMsgChannel = dev_driver_server_->GetMessageChannel();
    DevDriver::ClientId clientId = DevDriver::kBroadcastClientId;
    DevDriver::ClientMetadata filter = {};
    filter.clientType = DevDriver::Component::Tool;
    filter.status     = static_cast<DevDriver::StatusFlags>(
        DevDriver::ClientStatusFlags::DeveloperModeEnabled);

    if (pMsgChannel->FindFirstClient(filter, &clientId,
                                     DevDriver::kFindClientTimeout, &filter)
        != DevDriver::Result::Success) {
      delete dev_driver_server_;
      dev_driver_server_ = nullptr;
      return false;
    }

    // The FindFirstClient call above (DeveloperModeEnabled) already blocks up to
    // kFindClientTimeout ms, giving the tool's connection thread sufficient time to
    // open its DriverControl session and set PlatformHaltOnConnect before
    // StartEarlyDeviceInit() → DiscoverHaltRequests() runs.  A second FindFirstClient
    // here is redundant and causes a deadlock: it pumps messages on the receive thread
    // while m_sessionMutex may already be held by HandleReceivedSessionMessage, so a
    // transport error in Forward() → Disconnect() → ShutDownAllSessions() re-enters
    // the non-recursive mutex and hangs.
  }

  // Retrieve the RGP server.  It is owned by DevDriverServer; we hold a non-owning pointer.
  rgp_server_ = dev_driver_server_->GetRGPServer();
  if (rgp_server_ == nullptr) {
    delete dev_driver_server_;
    dev_driver_server_ = nullptr;
    return false;
  }

  user_event_ = new RgpSqttMarkerUserEventWithString;
  if (user_event_ == nullptr) {
    delete dev_driver_server_;
    dev_driver_server_ = nullptr;
    rgp_server_ = nullptr;
    return false;
  }

  // ── Mirror PAL's EarlyInitDevDriver() + RegisterRpcServices() sequence ────────
  // PAL NEVER calls DevDriverServer::Finalize().  That function sets m_isFinalized=true
  // on all protocol servers, permanently closing the RGP EnableProfilingRequest window.
  // Instead PAL registers the DriverControlServer directly on the message channel
  // (platform.cpp RegisterRpcServices() line 1258) and then calls StartEarlyDeviceInit().
  // The tool sends EnableProfilingRequest during the halt inside StartEarlyDeviceInit(),
  // while m_isFinalized is still false.  So we must follow the same pattern.

  // 1. Create and initialise RocTraceSession (RDF state machine).
  roc_trace_session_ = new ::roc::RocTraceSession();
  if (roc_trace_session_ == nullptr || !roc_trace_session_->Init()) {
    delete roc_trace_session_;
    roc_trace_session_ = nullptr;
    // Non-fatal: fall back to legacy RGP-only path.
  }

  // 2. Create RocUberTraceService + RocDriverUtilsService, register this as controller.
  if (roc_trace_session_ != nullptr) {
    uber_trace_svc_    = new ::roc::RocUberTraceService(roc_trace_session_);
    driver_utils_svc_  = new ::roc::RocDriverUtilsService(roc_trace_session_);
    // Register this capture manager as the trace controller so OnTraceRequested()
    // is invoked when a tool calls UberTrace::RequestTrace() via RPC.
    roc_trace_session_->RegisterController(this);
  }

  // 3. Create ddRpcServer and register UberTrace + DriverUtils RPC services.
  //    Also register the DriverControlServer on the message channel directly —
  //    mirrors PAL's RegisterRpcServices() (platform.cpp line 1258).
  // Register DriverControlServer on the message channel so it processes protocol messages
  // (StepDriver, ResumeDriver) during StartEarlyDeviceInit() halt.  Must happen regardless
  // of whether the RPC server creation succeeds.
  dev_driver_server_->GetMessageChannel()->RegisterProtocolServer(
      dev_driver_server_->GetDriverControlServer());

  DDRpcServerCreateInfo rpcInfo = {};
  rpcInfo.hConnection = reinterpret_cast<DDNetConnection>(
      dev_driver_server_->GetMessageChannel());
  DD_RESULT rpcResult = ddRpcServerCreate(&rpcInfo, &rpc_server_);
  fprintf(stderr, "[CLR-Init] ddRpcServerCreate result=%d rpc_server=%p\n",
          static_cast<int>(rpcResult), static_cast<void*>((void*)(uintptr_t)rpc_server_));
  if (rpcResult == DD_RESULT_SUCCESS) {
    if (uber_trace_svc_   != nullptr) {
      DD_RESULT regResult = UberTrace::RegisterService(rpc_server_, uber_trace_svc_);
      fprintf(stderr, "[CLR-Init] UberTrace service registered result=%d\n",
              static_cast<int>(regResult));
    }
    if (driver_utils_svc_ != nullptr) {
      DriverUtils::RegisterService(rpc_server_, driver_utils_svc_);
      fprintf(stderr, "[CLR-Init] DriverUtils service registered\n");
    }
  } else {
    LogError("RocUberTraceCaptureMgr: ddRpcServerCreate failed — UberTrace RPC unavailable");
    fprintf(stderr, "[CLR-Init] ddRpcServerCreate FAILED result=%d — UberTrace RPC unavailable\n",
            static_cast<int>(rpcResult));
  }
  fprintf(stderr, "[CLR-Init] roc_trace_session=%p controller=%s\n",
          static_cast<void*>(roc_trace_session_),
          (roc_trace_session_ && roc_trace_session_->HasController()) ? "registered" : "NOT registered");

  // 4. Enable RGP tracing BEFORE StartEarlyDeviceInit().
  //    The tool sends EnableProfilingRequest during the halt; the server accepts it
  //    only when (m_isFinalized==false && profilingStatus==Available).
  //    Since we never call DevDriverServer::Finalize(), m_isFinalized stays false.
  rgp_server_->EnableTraces();

  // 5. Signal DriverControlServer that early device init is starting.
  //    This may block if a tool requested HaltOnDeviceInit, giving it time to
  //    send EnableProfilingRequest and configure trace parameters.
  auto* pDriverControlServer = dev_driver_server_->GetDriverControlServer();
  if (pDriverControlServer != nullptr) {
    pDriverControlServer->StartEarlyDeviceInit();
  }

  return true;
}


// ================================================================================================
void RocUberTraceCaptureMgr::Destroy() {
  delete user_event_;
  user_event_ = nullptr;

  if (rgp_server_ != nullptr) {
    // Abort any in-progress trace so the RGP server reaches a clean Idle state.
    if (rgp_server_->IsTraceRunning()) {
      rgp_server_->AbortTrace();
    }
    rgp_server_->DisableTraces();
    rgp_server_ = nullptr;  // Owned by dev_driver_server_; do not delete.
  }

  FreeSqttResources();

  // Tear down RPC services + TraceSession in reverse-init order.
  // Mirrors PAL's Platform::DestroyRpcServices() + DestroyTraceSession().
  if (roc_trace_session_ != nullptr) {
    roc_trace_session_->UnregisterController(this);
  }

  // Wait for any in-flight CollectTrace RPC callback to finish before destroying
  // the RPC server.  Mirrors PAL's m_traceInactiveEvent.Wait(m_maxDeviceTimeout).
  // m_collecting is set in RequestTrace() and cleared at the very end of CollectTrace()
  // (after pfnEnd returns), so ddRpcServerDestroy cannot close the socket while
  // pfnWriteBytes is still transferring data.
  if (uber_trace_svc_ != nullptr) {
    fprintf(stderr, "[CLR-Destroy] WaitForCollectDone...\n");
    const bool done = uber_trace_svc_->WaitForCollectDone(30000);
    fprintf(stderr, "[CLR-Destroy] WaitForCollectDone: %s\n", done ? "done" : "TIMEOUT");
  }

  if (rpc_server_ != DD_API_INVALID_HANDLE) {
    ddRpcServerDestroy(rpc_server_);
    rpc_server_ = DD_API_INVALID_HANDLE;
  }
  delete driver_utils_svc_;
  driver_utils_svc_ = nullptr;
  delete uber_trace_svc_;
  uber_trace_svc_ = nullptr;
  delete roc_trace_session_;
  roc_trace_session_ = nullptr;

  delete dev_driver_server_;
  dev_driver_server_ = nullptr;

  trace_running_ = false;
}

// ================================================================================================
// Mirrors PAL's Platform::IsTracingEnabled():
//   returns true if the tool enabled UberTrace tracing (via RPC) OR any trace is active.
// Falls back to legacy RGP server state if TraceSession is not available.
bool RocUberTraceCaptureMgr::IsTracingEnabled() const {
  if (roc_trace_session_ == nullptr) return false;
  const ::roc::RocTraceSessionState state = roc_trace_session_->GetState();
  // Tracing is enabled when the tool has called EnableTracing() via RPC,
  // OR when any trace is active (not Idle/Ready/Completed).
  return roc_trace_session_->IsTracingEnabled() ||
         (state != ::roc::RocTraceSessionState::Ready &&
          state != ::roc::RocTraceSessionState::Completed);
}

// ================================================================================================
bool RocUberTraceCaptureMgr::Update() {
  return true;
}

// ================================================================================================
// Signals DriverControlServer that late device init is starting.
// Mirrors PAL's DriverControlServer::StartLateDeviceInit() call site.
// Produces "[DriverControlServer] Driver starting late device initialization".
void RocUberTraceCaptureMgr::StartLateDeviceInit() {
  if (dev_driver_server_ == nullptr) return;
  auto* pDcs = dev_driver_server_->GetDriverControlServer();
  if (pDcs != nullptr) {
    pDcs->StartLateDeviceInit();
  }
}

// ================================================================================================
// Signals DriverControlServer that device init is fully complete.
// Mirrors PAL's DriverControlServer::FinishDeviceInit() call site.
// Produces "[DriverControlServer] Driver device initialization finished".
void RocUberTraceCaptureMgr::FinishDeviceInit() {
  if (dev_driver_server_ == nullptr) return;
  auto* pDcs = dev_driver_server_->GetDriverControlServer();
  if (pDcs != nullptr) {
    pDcs->FinishDeviceInit();
  }
}

// ================================================================================================
// Waits for the driver to be resumed if it has been paused by the developer tools host.
void RocUberTraceCaptureMgr::WaitForDriverResume() {
  auto* pDriverControlServer = dev_driver_server_->GetDriverControlServer();
  assert(pDriverControlServer != nullptr);
  pDriverControlServer->DriverTick();
}


// ================================================================================================
// Mask of every shader engine present on the device.
uint32_t RocUberTraceCaptureMgr::AllSeMask() const {
  const uint32_t num_se = static_cast<uint32_t>(device_->info().numberOfShaderEngines_);
  return (num_se > 0 && num_se < 32u) ? ((1u << num_se) - 1u) : 0xFFFFFFFFu;
}

// ================================================================================================
// Which SEs the hardware captures at all.  Always every present SE, matching PAL: GpaSession
// gates capture on sampleConfig.sqtt.seMask (gpaSession.cpp), and palgpuopen.cpp never assigns
// that field, so it stays 0 == "all SEs".
uint32_t RocUberTraceCaptureMgr::CaptureSeMask() const { return AllSeMask(); }

// ================================================================================================
// Which captured SEs emit detailed (instruction) tokens.  This is what the tool's seMask
// actually means on the wire: dd_gpu_profiling.cpp sets rgpConfig.seMask from
// shaderEngineInstructionTraceMask, and palgpuopen.cpp routes it to sqtt.seDetailedMask.
// 0 means "all SEs" (PAL's TestSeMask convention, gpuPerfExperimentTraceSource.cpp).
uint32_t RocUberTraceCaptureMgr::DetailSeMask() const {
  if (!sqtt_instruction_tokens_) return 0u;
  const uint32_t all_se_mask = AllSeMask();
  const uint32_t requested = sqtt_se_mask_ & all_se_mask;
  return (requested != 0) ? requested : all_se_mask;
}

// ================================================================================================
// Bytes budgeted for one SE.  PAL grows the detailed SE's buffer 4x
// (DetailSqttSeBufferMultiplier, gpaSession.cpp) and leaves the lightweight SEs at 1x;
// aqlprofile splits the total buffer by the same weights.
uint64_t RocUberTraceCaptureMgr::PerSeCapacityBytes(uint32_t se_index) const {
  const uint64_t per_se_bytes = static_cast<uint64_t>(sqtt_memory_limit_mb_) * 1024u * 1024u;
  const bool detailed = ((DetailSeMask() >> se_index) & 1u) != 0;
  return detailed ? per_se_bytes * kDetailSeBufferMultiplier : per_se_bytes;
}

// ================================================================================================
// IRocTraceController::OnTraceRequested — called by RocTraceSession when a tool calls
// UberTrace::RequestTrace() via RPC.  Accept the trace immediately; SQTT hardware setup
// happens in PreDispatch once the preparation dispatches have run.
bool RocUberTraceCaptureMgr::OnTraceRequested(::roc::RocTraceSession* pSession) {
  prep_disp_count_ = 0;

  fprintf(stderr, "[CLR-Ctrl] OnTraceRequested: session=%p uber_trace_svc=%p\n",
          static_cast<void*>(pSession), static_cast<void*>(uber_trace_svc_));

  if (uber_trace_svc_ == nullptr) {
    fprintf(stderr, "[CLR-Ctrl] OnTraceRequested: REJECTED (no uber_trace_svc — config unavailable)\n");
    return false;
  }

  // OnTraceRequested is only ever called via the UberTrace RPC path (RocUberTraceService::RequestTrace).
  // Parameters come from ConfigureTraceParams() JSON, stored in uber_trace_svc_->GetTraceConfig().
  // Do NOT use rgp_server_->QueryTraceParameters() here: that struct is populated only by the
  // legacy RGP DevDriver protocol and stays all-zeros when ubertrace is the active path.
  {
    const auto& cfg       = uber_trace_svc_->GetTraceConfig();
    num_prep_frames_      = cfg.numPrepDispatches;
    sqtt_se_mask_         = cfg.seMask;
    sqtt_memory_limit_mb_ = cfg.sqttMemoryLimitInMb;
    sqtt_instruction_tokens_  = cfg.enableInstructionTokens;
    sqtt_capture_code_objects_= cfg.captureCodeObjects;

    // SQTT buffer sizing — mirrors PAL's GpaSession (gpaSession.cpp), where the tool's
    // gpuMemoryLimitInMb is a PER-SHADER-ENGINE budget: every SE is traced, a detailed SE gets
    // DetailSqttSeBufferMultiplier (4x) that budget and a lightweight SE gets 1x.  aqlprofile
    // treats output_buffer.size as a TOTAL and splits it by the same weights (sqtt_builder.h
    // GetSeCapacity), so hand it the weighted sum.  This must match aqlprofile's weighting
    // exactly or the last SE's slice is clipped; undersizing wraps a per-SE buffer on real
    // workloads and yields a malformed .rgp.
    const uint32_t capture_mask = CaptureSeMask();
    const uint32_t detail_mask  = DetailSeMask();
    uint32_t detail_se = 0, light_se = 0;
    for (uint32_t se = 0; se < 32u; ++se) {
      if (((capture_mask >> se) & 1u) == 0) continue;
      (((detail_mask >> se) & 1u) != 0) ? ++detail_se : ++light_se;
    }
    if (detail_se == 0 && light_se == 0) light_se = 1u;
    const size_t per_se_bytes = static_cast<size_t>(sqtt_memory_limit_mb_) * 1024u * 1024u;
    sqtt_output_size_ = per_se_bytes * (detail_se * kDetailSeBufferMultiplier + light_se);

    fprintf(stderr, "[CLR-Ctrl] OnTraceRequested: SQTT sizing perSE=%uMB capture=0x%x detail=0x%x"
            " (%ux%u + %ux1) => total=%zuMB\n",
            sqtt_memory_limit_mb_, capture_mask, detail_mask,
            detail_se, kDetailSeBufferMultiplier, light_se,
            sqtt_output_size_ / (1024u * 1024u));
    // Index-mode window: preparationStartIndex marks when prep counting begins;
    // captureDispatchCount drives the stop index (0 = unlimited).
    capture_index_mode_   = cfg.indexMode;
    capture_start_index_  = cfg.captureStartIndex;
    capture_stop_index_   = (cfg.indexMode && cfg.captureDispatchCount > 0)
                            ? cfg.captureStartIndex + cfg.numPrepDispatches + cfg.captureDispatchCount
                            : 0;

    fprintf(stderr, "[CLR-Ctrl] OnTraceRequested: numPrep=%u memMb=%u seMask=0x%x instrTokens=%d"
            " codeObj=%d indexMode=%d startIdx=%u stopIdx=%u\n",
            num_prep_frames_, cfg.sqttMemoryLimitInMb, sqtt_se_mask_,
            sqtt_instruction_tokens_, sqtt_capture_code_objects_,
            capture_index_mode_, capture_start_index_, capture_stop_index_);
  }

  sqtt_state_ = SqttState::Preparing;
  // AcceptTrace() opens the RDF chunk writer and advances state to Preparing.
  const bool accepted = pSession->AcceptTrace(this);
  fprintf(stderr, "[CLR-Ctrl] OnTraceRequested: AcceptTrace returned %s\n",
          accepted ? "true" : "false");
  return accepted;
}

// ================================================================================================
// Called by RocTraceSession on the DevDriver RPC thread when the tool cancels the trace.
// We cannot submit AQL stop packets here (wrong thread).  Set pending_abort_ so the
// next PostDispatch call (on the GPU dispatch thread) does the actual hardware stop.
// If SQTT was still Preparing (start packet not yet submitted), just reset state directly.
void RocUberTraceCaptureMgr::OnTraceCanceled() {
  if (sqtt_state_ == SqttState::Running) {
    // Signal the dispatch thread to stop hardware on the next PostDispatch.
    pending_abort_.store(true, std::memory_order_release);
  } else {
    // Preparing or Idle — no GPU work in flight yet; safe to reset directly.
    sqtt_state_    = SqttState::Idle;
    trace_running_ = false;
  }
}

// ================================================================================================
void RocUberTraceCaptureMgr::OnTraceFinished() {
  // SQTT stop + collect already done in PostDispatch/FinishRGPTrace before EndTrace().
  sqtt_state_    = SqttState::Idle;
  trace_running_ = false;
}

// ================================================================================================
// BeginSqttTrace — obtains aqlprofile extension table, sets up TRACE profile, allocates
// buffers, populates and submits the start AQL packet (blocking).
bool RocUberTraceCaptureMgr::BeginSqttTrace(VirtualGPU* gpu) {
  fprintf(stderr, "[CLR-Ctrl] BeginSqttTrace: gpu=%p disp=%llu memMb=%u seMask=0x%x\n",
          static_cast<void*>(gpu),
          static_cast<unsigned long long>(global_disp_count_),
          static_cast<uint32_t>(sqtt_output_size_ / (1024u * 1024u)),
          sqtt_se_mask_);

  // Guard: if output size is zero the config was never properly set — do not start SQTT,
  // which would leave trace_running_ false and prevent IsTraceRunning() returning true.
  if (sqtt_output_size_ == 0) {
    fprintf(stderr, "[CLR-Ctrl] BeginSqttTrace: REJECTED (sqtt_output_size_==0, config not set)\n");
    sqtt_state_ = SqttState::Idle;
    return false;
  }

  // Obtain the aqlprofile extension function table via the HSA extension mechanism.
  // Mirrors PerfCounterProfile::Create() — same extension, TRACE type instead of PMC.
  if (Hsa::system_get_major_extension_table(
          HSA_EXTENSION_AMD_AQLPROFILE, hsa_ven_amd_aqlprofile_VERSION_MAJOR,
          sizeof(hsa_ven_amd_aqlprofile_pfn_t), &sqtt_api_) != HSA_STATUS_SUCCESS) {
    LogError("SQTT: failed to obtain aqlprofile extension table");
    return false;
  }

  // Configure profile for SQTT (thread-trace) capture.
  memset(&sqtt_profile_, 0, sizeof(sqtt_profile_));
  sqtt_profile_.agent  = device_->getBackendDevice();
  sqtt_profile_.type   = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_TRACE;
  sqtt_profile_.events = nullptr;
  sqtt_profile_.event_count = 0;

  // Query required command buffer size (aqlprofile tells us how much PM4 space it needs).
  // ATT_BUFFER_SIZE parameter and output_buffer are set below once out_size_mb is known.
  uint32_t cmd_size = 0;
  sqtt_api_.hsa_ven_amd_aqlprofile_get_info(
      &sqtt_profile_, HSA_VEN_AMD_AQLPROFILE_INFO_COMMAND_BUFFER_SIZE, &cmd_size);
  if (cmd_size == 0) cmd_size = 4096;

  // Build aqlprofile parameter list from DevDriver trace configuration.
  // All parameters were read from QueryTraceParameters() in OnTraceRequested().
  const uint32_t out_size_mb = static_cast<uint32_t>(sqtt_output_size_ / (1024u * 1024u));

  // Max parameters: ATT_BUFFER_SIZE + SE_MASK + DETAIL_SE_MASK + SIMD_SELECTION + OCCUPANCY_MODE.
  hsa_ven_amd_aqlprofile_parameter_t sqtt_params[5];
  uint32_t param_count = 0;

  // ATT_BUFFER_SIZE (MB) — always required; must match allocated output buffer.
  sqtt_params[param_count++] = { HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE,
                                  out_size_mb };

  // SE_MASK is a capture-enable gate: an SE outside it gets target_cu_per_se = -1 and produces
  // no data at all (sqtt_builder.h).  It must be passed explicitly — omitting it falls back to
  // aqlprofile's default 0x11, which on a 4-SE part captures only SE0 and halves the per-SE
  // buffer.  We always capture every SE, as PAL does (sampleConfig.sqtt.seMask is left 0).
  const uint32_t capture_se_mask = CaptureSeMask();
  sqtt_params[param_count++] = { HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK,
                                  capture_se_mask };

  // DETAIL_SE_MASK is the counterpart to PAL's sqtt.seDetailedMask: every SE in SE_MASK keeps
  // capturing, but only these emit instruction tokens; the rest get aqlprofile's no-detail
  // token mask and still contribute wave/event tokens for occupancy.  Only meaningful when
  // instruction tokens were requested at all — otherwise OCCUPANCY_MODE below covers it.
  if (sqtt_instruction_tokens_) {
    sqtt_params[param_count++] = { HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_DETAIL_SE_MASK,
                                    DetailSeMask() };
  }

  // SIMD_SELECTION picks the SIMD detailed tokens come from.  On gfx12 SQ_THREAD_TRACE_MASK.
  // SIMD_SEL is a 2-bit selector, not the gfx9-era "all SIMDs" bitmask, so 0xF truncates to
  // SIMD 3.  The value is echoed into the SQTT header's detail_simd_id, which RGP assumes is 0
  // when indexing instruction-timing wave slots; anything else loads as malformed.  PAL always
  // programs SIMD_SEL = 0, "detailed tokens from SIMD 0" (gfx12PerfExperiment.cpp).
  sqtt_params[param_count++] = { HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION, 0u };

  // OCCUPANCY_MODE — suppress instruction token hardware capture when not requested.
  // aqlprofile defaults to full token capture (INST/INST_PC bits set in TOKEN_MASK);
  // OCCUPANCY_MODE=1 switches to a lightweight token mask that excludes instruction tokens.
  // Mirrors rocprofiler-sdk's no_detail_simd → OCCUPANCY_MODE=1 mapping.
  if (!sqtt_instruction_tokens_) {
    sqtt_params[param_count++] = { HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE, 1u };
  }

  sqtt_profile_.parameters      = sqtt_params;
  sqtt_profile_.parameter_count = param_count;

  // Command buffer: fine-grained host memory (CPU writes PM4, GPU/CP reads via DMA).
  sqtt_cmd_buf_ = device_->hostAlloc(cmd_size, /*alignment=*/4096,
                                     Device::MemorySegment::kAtomics);
  if (sqtt_cmd_buf_ == nullptr) {
    LogError("SQTT: failed to allocate command buffer");
    return false;
  }

  // Small fine-grained host buffer for WriteMarker NOP PM4.  The vendor-specific AQL
  // packet uses an IT_INDIRECT_BUFFER jump into GPU-accessible memory; inline stack
  // buffers are rejected by the MEC firmware (EC_QUEUE_PACKET_VENDOR_UNSUPPORTED).
  marker_cmd_buf_ = device_->hostAlloc(kMarkerRingSize * kMarkerSlotBytes,
                                       /*alignment=*/256, Device::MemorySegment::kNoAtomics);
  if (marker_cmd_buf_ == nullptr) {
    LogError("SQTT: failed to allocate marker command buffer");
    FreeSqttResources();
    return false;
  }
  sqtt_cmd_buf_size_            = cmd_size;
  sqtt_profile_.command_buffer.ptr  = sqtt_cmd_buf_;
  sqtt_profile_.command_buffer.size = cmd_size;

  // Output buffer: GPU device-local memory (VRAM). The GPU writes SQTT thread-trace data
  // directly here during capture. After the read packet completes, we copy to host for RDF.
  // Using deviceLocalAlloc (gpuvm_segment_) — no CPU atomics needed, coarse-grained is fine.
  Device::AllocationFlags devFlags = {};
  sqtt_output_ = device_->deviceLocalAlloc(sqtt_output_size_, devFlags);
  if (sqtt_output_ == nullptr) {
    LogError("SQTT: failed to allocate device-local output buffer; falling back to host memory");
    sqtt_output_ = device_->hostAlloc(sqtt_output_size_, /*alignment=*/4096,
                                      Device::MemorySegment::kAtomics);
  }
  if (sqtt_output_ == nullptr) {
    LogError("SQTT: failed to allocate output buffer");
    FreeSqttResources();
    return false;
  }
  sqtt_profile_.output_buffer.ptr  = sqtt_output_;
  sqtt_profile_.output_buffer.size = sqtt_output_size_;

  // Diagnostic: dump the profile setup the HW is told to capture.
  fprintf(stderr, "[CLR-Diag] BeginSqttTrace: agent=%p type=%d param_count=%u out=%p out_size=%u"
          " cmd=%p cmd_size=%u\n",
          reinterpret_cast<void*>(sqtt_profile_.agent.handle),
          static_cast<int>(sqtt_profile_.type), sqtt_profile_.parameter_count,
          sqtt_profile_.output_buffer.ptr, sqtt_profile_.output_buffer.size,
          sqtt_profile_.command_buffer.ptr, sqtt_profile_.command_buffer.size);
  for (uint32_t i = 0; i < param_count; ++i) {
    fprintf(stderr, "[CLR-Diag] BeginSqttTrace: param[%u] name=%d value=0x%x\n",
            i, static_cast<int>(sqtt_params[i].parameter_name), sqtt_params[i].value);
  }

  // Populate the start AQL packet (pm4_command[] only; header set by dispatchCounterAqlPacket).
  memset(&sqtt_start_packet_, 0, sizeof(sqtt_start_packet_));
  const hsa_status_t start_status =
      sqtt_api_.hsa_ven_amd_aqlprofile_start(&sqtt_profile_, &sqtt_start_packet_);
  if (start_status != HSA_STATUS_SUCCESS) {
    const char* err = nullptr;
    if (sqtt_api_.hsa_ven_amd_aqlprofile_error_string != nullptr) {
      sqtt_api_.hsa_ven_amd_aqlprofile_error_string(&err);
    }
    fprintf(stderr, "[CLR-Diag] BeginSqttTrace: aqlprofile_start FAILED status=%d err=%s\n",
            static_cast<int>(start_status), err ? err : "(none)");
    LogError("SQTT: hsa_ven_amd_aqlprofile_start failed");
    FreeSqttResources();
    return false;
  }
  fprintf(stderr, "[CLR-Diag] BeginSqttTrace: aqlprofile_start OK; out_size after start=%u\n",
          sqtt_profile_.output_buffer.size);

  // Pipeline drain before arming SQTT — mirrors PAL IssueBegin's WriteWaitIdle
  // (gfx12PerfExperiment.cpp:1902), which precedes WriteStartThreadTraces: "WaitIdle ensures the
  // work before Begin is not profiled in this experiment."  releaseGpuMemoryFence() is the CLR
  // equivalent: a SYSTEM-scope barrier-AND the CP turns into an EOP release_mem plus cache
  // writeback/invalidate, then waits on its completion signal.  Without it the window is armed
  // while earlier pipelined waves are still in flight and they are swept into the trace.
  fprintf(stderr, "[CLR-Ctrl] BeginSqttTrace: pipeline drain (idle) before SQTT start\n");
  gpu->releaseGpuMemoryFence();

  // Submit start packet — blocking so SQTT is active before the next dispatch.
  gpu->dispatchCounterAqlPacket(&sqtt_start_packet_, PerfCounter::ROC_GFX9,
                                /*blocking=*/true, nullptr);
  fprintf(stderr, "[CLR-Diag] BeginSqttTrace: start packet submitted (blocking)\n");

  // No drain after arming: PAL's only WriteWaitIdle in IssueBegin is the pre-arm one
  // (gfx12PerfExperiment.cpp:1902); WriteStartThreadTraces (:1933) has no trailing wait.

  sqtt_state_    = SqttState::Running;
  trace_running_ = true;
  trace_gpu_     = gpu;  // remembered for OnTraceCanceled() deferred stop
  fprintf(stderr, "[CLR-Ctrl] BeginSqttTrace: SQTT started, state=Running\n");

  // For relative-mode ubertrace captures (captureMode == "relative"), the stop index is not
  // known until the trace actually starts.  Compute it now from the current dispatch count.
  // Index-mode captures already have capture_stop_index_ set in OnTraceRequested(); skip those.
  if (!capture_index_mode_ && capture_stop_index_ == 0) {
    const uint32_t count = uber_trace_svc_ != nullptr
                           ? uber_trace_svc_->GetTraceConfig().captureDispatchCount : 0;
    if (count > 0) {
      capture_stop_index_ = static_cast<uint32_t>(global_disp_count_) + count;
    }
  }
  // Notify RGP server if the tool used the legacy RGP protocol (IsTracePending() was true).
  // Never do this in the UberTrace path: rgp_server_->BeginTrace() sets IsTraceRunning()=true,
  // which triggers the legacy PostDispatch auto-stop in FinishRGPTrace, and the resulting
  // rgp_server_->EndTrace() message causes RDP to disconnect the UberTrace poll thread.
  if (roc_trace_session_ == nullptr && rgp_server_ != nullptr && rgp_server_->IsTracePending()) {
    rgp_server_->BeginTrace();
  }
  fprintf(stderr, "[CLR-Ctrl] BeginSqttTrace: rgp IsTracePending=%d IsTraceRunning=%d"
          " (ubertrace=%s)\n",
          (rgp_server_ != nullptr ? (int)rgp_server_->IsTracePending() : -1),
          (rgp_server_ != nullptr ? (int)rgp_server_->IsTraceRunning() : -1),
          roc_trace_session_ != nullptr ? "yes" : "no");
  // Advance UberTrace session: Preparing → Running.
  if (roc_trace_session_ != nullptr) {
    roc_trace_session_->BeginTrace();
  }
  return true;
}

// ================================================================================================
// EndSqttTrace — populates and submits the stop + read AQL packets (both blocking).
void RocUberTraceCaptureMgr::EndSqttTrace(VirtualGPU* gpu) {
  fprintf(stderr, "[CLR-Ctrl] EndSqttTrace: gpu=%p disp=%llu\n",
          static_cast<void*>(gpu),
          static_cast<unsigned long long>(global_disp_count_));
  if (sqtt_state_ != SqttState::Running) return;

  // Pipeline drain before stopping SQTT — mirrors PAL IssueEnd, where WriteStopAndSample
  // WaitIdles (gfx12PerfExperiment.cpp:2006) prior to WriteStopThreadTraces (:2014).  The
  // profiled dispatch retires inside the window and no later work leaks in after it closes.
  // With the pre-arm drain this brackets the window to exactly the profiled dispatch.
  fprintf(stderr, "[CLR-Ctrl] EndSqttTrace: pipeline drain (idle) before SQTT stop\n");
  gpu->releaseGpuMemoryFence();

  memset(&sqtt_stop_packet_, 0, sizeof(sqtt_stop_packet_));
  const hsa_status_t stop_status =
      sqtt_api_.hsa_ven_amd_aqlprofile_stop(&sqtt_profile_, &sqtt_stop_packet_);
  if (stop_status == HSA_STATUS_SUCCESS) {
    gpu->dispatchCounterAqlPacket(&sqtt_stop_packet_, PerfCounter::ROC_GFX9,
                                  /*blocking=*/true, nullptr);
    fprintf(stderr, "[CLR-Diag] EndSqttTrace: stop packet submitted (blocking)\n");
  } else {
    const char* err = nullptr;
    if (sqtt_api_.hsa_ven_amd_aqlprofile_error_string != nullptr) {
      sqtt_api_.hsa_ven_amd_aqlprofile_error_string(&err);
    }
    fprintf(stderr, "[CLR-Diag] EndSqttTrace: aqlprofile_stop FAILED status=%d err=%s\n",
            static_cast<int>(stop_status), err ? err : "(none)");
  }

  // No drain after stopping: PAL's post-stop WriteWaitIdle (gfx12PerfExperiment.cpp:2023) is
  // gated on spmTraceEnabled and never runs for a pure SQTT trace.  Buffer visibility before the
  // read is already guaranteed by the stop itself, which polls SQ_THREAD_TRACE_STATUS.FINISH_DONE
  // (:2714) then BUSY (:2732); aqlprofile's gfx12 stop polls the same bits and is blocking.

  memset(&sqtt_read_packet_, 0, sizeof(sqtt_read_packet_));
  const hsa_status_t read_status =
      sqtt_api_.hsa_ven_amd_aqlprofile_read(&sqtt_profile_, &sqtt_read_packet_);
  if (read_status == HSA_STATUS_SUCCESS) {
    gpu->dispatchCounterAqlPacket(&sqtt_read_packet_, PerfCounter::ROC_GFX9,
                                  /*blocking=*/true, nullptr);
    fprintf(stderr, "[CLR-Diag] EndSqttTrace: read packet submitted (blocking);"
            " out_size after read=%u\n", sqtt_profile_.output_buffer.size);
  } else {
    const char* err = nullptr;
    if (sqtt_api_.hsa_ven_amd_aqlprofile_error_string != nullptr) {
      sqtt_api_.hsa_ven_amd_aqlprofile_error_string(&err);
    }
    fprintf(stderr, "[CLR-Diag] EndSqttTrace: aqlprofile_read FAILED status=%d err=%s\n",
            static_cast<int>(read_status), err ? err : "(none)");
  }

  sqtt_state_    = SqttState::WaitingForResults;
  trace_running_ = false;
}

// Per-SE SQTT buffer extent within the host-side copy of sqtt_output_.
struct SeEntry {
  uint32_t se_index;  // physical shader engine (aqlprofile sample_id), NOT the callback ordinal
  size_t offset;      // byte offset from start of host_buf
  size_t size;        // bytes written by GPU for this SE
};

// ================================================================================================
// BuildRgpFileBlob — assembles a complete .rgp file blob from per-SE SQTT data.
// Mirrors what PAL's GpaSession::GetResults() produces so the legacy rgp_server_ protocol
// delivers a file the RGP tool can open directly.
//
// host_buf  — host-side copy of the full sqtt_output_ VRAM buffer.
// se_entries — per-SE {offset, size} within host_buf, one entry per shader engine,
//              in SE index order as reported by hsa_ven_amd_aqlprofile_iterate_data.
static std::vector<uint8_t> BuildRgpFileBlob(const Device* device,
                                              const void* host_buf,
                                              const std::vector<SeEntry>& se_entries) {
  using namespace RgpFile;

  const device::Info& di  = device->info();
  const amd::Isa&     isa = device->isa();
  const uint32_t      maj = isa.versionMajor();
  const uint32_t      min = isa.versionMinor();
  const int           num_se = static_cast<int>(se_entries.size());

  // File header
  FileHeader fh = {};
  fh.magicNumber  = SQTT_FILE_MAGIC_NUMBER;
  fh.versionMajor = RGP_FILE_FORMAT_SPEC_MAJOR_VER;
  fh.versionMinor = RGP_FILE_FORMAT_SPEC_MINOR_VER;
  fh.flags.noQueueSemaphoreTimeStamps = 1;  // no queue timing in the ROC SQTT path
  fh.chunkOffset  = static_cast<int32_t>(sizeof(FileHeader));
  {
    time_t now = time(nullptr);
    struct tm t = {};
#if defined(_WIN32)
    localtime_s(&t, &now);
#else
    localtime_r(&now, &t);
#endif
    fh.second = t.tm_sec; fh.minute = t.tm_min; fh.hour = t.tm_hour;
    fh.dayInMonth = t.tm_mday; fh.month = t.tm_mon; fh.year = t.tm_year;
    fh.dayInWeek = t.tm_wday; fh.dayInYear = t.tm_yday; fh.isDaylightSavings = t.tm_isdst;
  }

  // HSA agent properties shared across chunks
  uint64_t ts_freq = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY),
                      &ts_freq);
  uint32_t mem_width = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_WIDTH),
                      &mem_width);
  uint32_t max_waves_per_cu = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU),
                      &max_waves_per_cu);
  // Physical topology, queried raw from HSA (before rocdevice.cpp's WGP adjustments).
  uint32_t phys_simd_per_cu = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU),
                      &phys_simd_per_cu);
  uint32_t phys_se_count = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ENGINES),
                      &phys_se_count);
  uint32_t phys_cu_total = 0;
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                      &phys_cu_total);
  // Cache sizes, indexed [CacheLevel-1]: [0] = L1 per CU, [1] = L2 total, [2] = L3 (MALL /
  // Infinity Cache).  Only [2] is used -- it is per-ASIC (Navi44 32 MB, Navi48 64 MB) so a
  // table would be guesswork, and it matches PAL's mallSizeInBytes exactly.  [0] is NOT the
  // TCP size PAL reports (see GfxVerToAsicConstants) and [1] already arrives via l2CacheSize_.
  // Base HSA enum, so unlike the HSA_AMD_* queries above it needs no cast.  Instruction and
  // scalar caches never appear here at all: ROCr drops every cache carrying the Instruction
  // bit (amd_gpu_agent.cpp InitCacheList).
  uint32_t cache_sizes[4] = {};
  Hsa::agent_get_info(device->getBackendDevice(), HSA_AGENT_INFO_CACHE_SIZE, cache_sizes);
  // APU vs discrete, used to pick the memory technology below.
  uint8_t mem_props[8] = {};
  Hsa::agent_get_info(device->getBackendDevice(),
                      static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_PROPERTIES),
                      mem_props);
  const bool is_apu = (mem_props[0] & HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU) != 0;

  // CPU info chunk — vendor/brand/cores left zero (not exposed via HSA for compute).
  CpuInfo cpu = {};
  cpu.header = MakeChunkHeader(kCpuInfo, 0, static_cast<int32_t>(sizeof(CpuInfo)));
  cpu.cpuTimestampFrequency = ts_freq;

  // ASIC info chunk
  AsicInfo asic = {};
  asic.header = MakeChunkHeader(kAsicInfo, 0, static_cast<int32_t>(sizeof(AsicInfo)));
  {
    const uint64_t engine_mhz     = di.maxEngineClockFrequency_;
    const uint64_t mem_mhz        = di.maxMemoryClockFrequency_;
    // RGP/PAL describe the ASIC in physical terms (an RDNA CU is 2 SIMD32), so query HSA
    // directly rather than reuse device::Info fields that rocdevice.cpp mutates for WGP mode
    // (simdPerCU_ doubled, CU counts halved). shaderEngines is the physical chip total, not the
    // captured-SE count: AsicInfo describes the whole chip, and each SqttData chunk carries its
    // own shader_engine index.
    const uint32_t phys_cu     = (phys_cu_total > 0) ? phys_cu_total : di.maxComputeUnits_;
    const int32_t  se_count    = static_cast<int32_t>(phys_se_count > 0 ? phys_se_count : 1u);
    const uint32_t simd_per_cu = (phys_simd_per_cu > 0) ? phys_simd_per_cu : di.simdPerCU_;
    const uint32_t waves_per_simd = (simd_per_cu > 0) ? (max_waves_per_cu / simd_per_cu) : max_waves_per_cu;
    // SGPRs per SIMD: gfx10+ (RDNA) do not share SGPRs between waves, so device::Info holds
    // UINT32_MAX as a sentinel. RGP/PAL report the physical count, which PAL derives as
    // wavesPerSimd * 128 (e.g. gfx12: 16 * 128 = 2048). Pre-RDNA keep the device::Info value.
    const int32_t  sgprs_per_simd = (maj >= 10) ? static_cast<int32_t>(waves_per_simd * 128u)
                                                : static_cast<int32_t>(di.sgprsPerSimd_);

    asic.traceShaderCoreClock       = engine_mhz * 1000000ULL;
    asic.traceMemoryClock           = mem_mhz    * 1000000ULL;
    asic.maxShaderCoreClock         = engine_mhz * 1000000ULL;
    asic.maxMemoryClock             = mem_mhz    * 1000000ULL;
    asic.gpuTimestampFrequency      = ts_freq;
    asic.deviceId                   = static_cast<int32_t>(di.pcieDeviceId_);
    // deviceRevisionId is the PCI revision byte, filled from the OS further down — not
    // HSA_AMD_AGENT_INFO_ASIC_REVISION, which is a different (4-bit) quantity.
    asic.vgprsPerSimd               = static_cast<int32_t>(di.vgprsPerSimd_);
    asic.minimumVgprAlloc           = static_cast<int32_t>(di.vgprAllocGranularity_);
    asic.vgprAllocGranularity       = static_cast<int32_t>(di.vgprAllocGranularity_);
    asic.sgprsPerSimd               = sgprs_per_simd;
    asic.simdPerComputeUnit         = static_cast<int32_t>(simd_per_cu);
    asic.wavefrontsPerSimd          = static_cast<int32_t>(waves_per_simd);
    asic.ldsSize                    = static_cast<int32_t>(isa.localMemSizePerCU());
    asic.gfxIpLevel                 = GfxVerToIpLevel(maj, min);
    asic.gpuType                    = is_apu ? kGpuIntegrated : kGpuDiscrete;
    asic.vramBusWidth               = static_cast<int32_t>(mem_width);
    asic.vramSize                   = static_cast<int64_t>(di.globalMemSize_);
    asic.l2CacheSize                = static_cast<int32_t>(di.l2CacheSize_);
    // Caches and memory config RGP shows in its System information pane.  Only the MALL is
    // queryable; the rest come from the per-GFXIP table, as they do in PAL.
    const AsicConstants ac          = GfxVerToAsicConstants(maj, min, is_apu);
    asic.l1CacheSize                = static_cast<int32_t>(ac.vectorL1CacheSizePerCu);
    asic.mallCacheSize              = cache_sizes[2];
    asic.gl1CacheSize               = ac.gl1CacheSizePerSa;
    asic.instructionCacheSize       = ac.instCacheSizePerCu;
    asic.scalarCacheSize            = ac.scalarCacheSizePerCu;
    asic.memoryChipType             = MemKindToSqttMemType(ac.memKind);
    asic.memoryOpsPerClock          = ac.memoryOpsPerClock;
    asic.minimumSgprAlloc           = static_cast<int32_t>(ac.minSgprAlloc);
    asic.sgprAllocGranularity       = static_cast<int32_t>(ac.sgprAllocGranularity);
    asic.hardwareContexts           = static_cast<int32_t>(ac.hardwareContexts);
    // PAL: primsPerClock = numShaderEngines (gfx9Device.cpp:7090, gfx12Device.cpp:570).
    asic.primsPerClock              = static_cast<float>(se_count);
    asic.deviceRevisionId           = static_cast<int32_t>(
        QueryPciRevisionId(di.pciDomainID, di.deviceTopology_.pcie.bus,
                           di.deviceTopology_.pcie.device, di.deviceTopology_.pcie.function,
                           di.pcieDeviceId_));
    // LDS allocation granularity in bytes.  GFX10.3 uses 256 DWORDs (1024 B);
    // all other supported GFX (9/10.1/11/12) use 128 DWORDs (512 B).
    asic.ldsGranularity             = (maj == 10 && min >= 3) ? 1024u : 512u;
    asic.shaderEngines              = se_count;
    asic.computeUnitPerShaderEngine = (se_count > 0)
                                      ? static_cast<int32_t>(phys_cu / se_count) : 0;
    strncpy(asic.gpuName, di.boardName_, sizeof(asic.gpuName) - 1);

    // Fill cuMask[se][sa]: HSA has no per-SE/SA mask API, so derive from topology.
    // All CUs are assumed active (no partial harvesting visibility through HSA).
    uint32_t sa_per_se = 1;
    Hsa::agent_get_info(device->getBackendDevice(),
                        static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ARRAYS_PER_SE),
                        &sa_per_se);
    if (sa_per_se < 1) sa_per_se = 1;

    const uint32_t cu_per_sa = (se_count > 0 && sa_per_se > 0)
                                ? (phys_cu / (static_cast<uint32_t>(se_count) * sa_per_se)) : 0;
    // Build a mask with all cu_per_sa low bits set (max 16 bits per the cuMask field width).
    const uint16_t active_cu_mask = (cu_per_sa >= 16) ? 0xFFFFu
                                  : (cu_per_sa > 0)   ? static_cast<uint16_t>((1u << cu_per_sa) - 1u)
                                  : 0u;
    for (uint32_t se = 0; se < static_cast<uint32_t>(se_count) && se < kMaxNumSE; ++se) {
      for (uint32_t sa = 0; sa < sa_per_se && sa < kSaPerSE; ++sa) {
        asic.cuMask[se][sa] = active_cu_mask;
      }
    }
  }

  // API info chunk
  ApiInfo api = {};
  api.header        = MakeChunkHeader(kApiInfo, 0, static_cast<int32_t>(sizeof(ApiInfo)));
  api.apiType       = amd::IS_HIP ? kApiHip : kApiOpenCl;
  api.profilingMode = kProfilingModePresent;

  // Queue event timings chunk — empty (no queue semaphore timestamps in HIP compute path).
  // The chunk is mandatory for RGP to load the file.
  QueueEventTimings qt = {};
  qt.header = MakeChunkHeader(kQueueEventTimings, 0, static_cast<int32_t>(sizeof(QueueEventTimings)));
  // All record counts and sizes remain zero.

  // Clock calibration chunk — CPU timestamp from HSA, GPU timestamp left 0.
  ClockCalibration cc = {};
  cc.header = MakeChunkHeader(kClockCalibration, 0, static_cast<int32_t>(sizeof(ClockCalibration)));
  cc.cpuTimestamp = GetSystemTimestamp();

  // Compute total blob size: fixed chunks + per-SE (SqttDesc + SqttData + raw bytes).
  size_t total = sizeof(FileHeader) + sizeof(CpuInfo) + sizeof(AsicInfo) + sizeof(ApiInfo)
               + sizeof(QueueEventTimings) + sizeof(ClockCalibration);
  for (const auto& se : se_entries) {
    total += sizeof(SqttDesc) + sizeof(SqttData) + se.size;
  }

  std::vector<uint8_t> blob(total, 0);
  uint8_t* p          = blob.data();
  size_t   cur_offset = 0;  // tracks current write position (== absolute file offset)

  auto append = [&](const void* src, size_t n) {
    memcpy(p, src, n);
    p          += n;
    cur_offset += n;
  };

  append(&fh,   sizeof(fh));
  append(&cpu,  sizeof(cpu));
  append(&asic, sizeof(asic));
  append(&api,  sizeof(api));
  append(&qt,   sizeof(qt));
  append(&cc,   sizeof(cc));

  // One SqttDesc + SqttData + raw-bytes triple per shader engine — mirrors gpaSession.cpp:4860.
  const SqttVersion sqtt_ver = GfxVerToSqttVersion(maj, min);
  for (int i = 0; i < num_se; i++) {
    const size_t se_size = se_entries[i].size;

    SqttDesc desc = {};
    desc.header            = MakeChunkHeader(kSqttDesc, i, static_cast<int32_t>(sizeof(SqttDesc)));
    // Physical SE index from aqlprofile, not the loop ordinal (they diverge once the capture
    // mask is sparse).
    desc.shaderEngineIndex = static_cast<int32_t>(se_entries[i].se_index);
    desc.sqttVersion       = sqtt_ver;
    append(&desc, sizeof(desc));

    // data.offset is the absolute file offset of the raw SQTT bytes for this SE,
    // which immediately follow the SqttData header.
    SqttData data = {};
    data.header = MakeChunkHeader(kSqttData, i,
                                  static_cast<int32_t>(sizeof(SqttData) + se_size));
    data.offset = static_cast<int32_t>(cur_offset + sizeof(SqttData));
    data.size   = static_cast<int32_t>(se_size);
    append(&data, sizeof(data));

    append(static_cast<const uint8_t*>(host_buf) + se_entries[i].offset, se_size);
  }

  return blob;
}

// ================================================================================================
// CollectSqttResults — reads per-SE trace extents via iterate_data, DMA-copies the full
// device-local buffer to host, builds a complete .rgp file blob, and delivers it.
void RocUberTraceCaptureMgr::CollectSqttResults(VirtualGPU* /*gpu*/) {
  fprintf(stderr, "[CLR-Ctrl] CollectSqttResults: state=%d output=%p size=%zu\n",
          static_cast<int>(sqtt_state_), sqtt_output_,
          static_cast<size_t>(sqtt_output_size_));
  if (sqtt_state_ != SqttState::WaitingForResults || sqtt_output_ == nullptr) return;

  // Collect per-SE {offset_from_base, size} pairs.
  // iterate_data fires once per shader engine for TRACE_DATA; sample_id is the SE index.
  // trace_data.ptr is an absolute pointer into sqtt_output_ (VRAM).
  struct IterCtx {
    void*                base;
    std::vector<SeEntry> entries;
  };
  IterCtx iter_ctx = { sqtt_output_, {} };

  // Snapshot the allocated size NOW, before iterate_data may call into the aqlprofile
  // runtime and corrupt sqtt_output_size_ via sqtt_profile_ write-back.
  // (aqlprofile encodes a packed GPU descriptor into output_buffer.size after the read
  //  packet completes, which on Windows overwrites sqtt_output_size_ if it is adjacent.)
  const size_t allocated_size = sqtt_output_size_;

  const hsa_status_t iter_status = sqtt_api_.hsa_ven_amd_aqlprofile_iterate_data(
      &sqtt_profile_,
      [](hsa_ven_amd_aqlprofile_info_type_t type,
         hsa_ven_amd_aqlprofile_info_data_t* data, void* ud) -> hsa_status_t {
        auto* ctx = reinterpret_cast<IterCtx*>(ud);
        // Diagnostic: log every callback invocation and its type, not just TRACE_DATA.
        fprintf(stderr, "[CLR-Diag] iterate_data cb: type=%d sample_id=%u trace_ptr=%p"
                " trace_size=%u\n",
                static_cast<int>(type), data->sample_id, data->trace_data.ptr,
                data->trace_data.size);
        if (type == HSA_VEN_AMD_AQLPROFILE_INFO_TRACE_DATA) {
          const size_t offset = static_cast<uint8_t*>(data->trace_data.ptr)
                              - static_cast<uint8_t*>(ctx->base);
          // Keep sample_id: it is the physical SE index, which only coincides with the
          // callback ordinal when the capture mask is dense and starts at SE0.
          ctx->entries.push_back({data->sample_id, offset, data->trace_data.size});
          fprintf(stderr, "[CLR-Ctrl] CollectSqttResults: SE entry se=%u offset=%zu size=%zu\n",
                  data->sample_id, offset, static_cast<size_t>(data->trace_data.size));
        }
        return HSA_STATUS_SUCCESS;
      },
      &iter_ctx);
  if (iter_status != HSA_STATUS_SUCCESS) {
    const char* err = nullptr;
    if (sqtt_api_.hsa_ven_amd_aqlprofile_error_string != nullptr) {
      sqtt_api_.hsa_ven_amd_aqlprofile_error_string(&err);
    }
    fprintf(stderr, "[CLR-Diag] CollectSqttResults: iterate_data FAILED status=%d err=%s\n",
            static_cast<int>(iter_status), err ? err : "(none)");

    // OUT_OF_RESOURCES means the SQTT ring buffer overflowed/wrapped: the hardware
    // overwrote the start of the trace, so the captured data is not just truncated but
    // uninterpretable. Do NOT emit a .rgp from it — a malformed file is worse than none.
    // Abort the capture: skip the DMA copy, skip RDF chunk writes, cancel the trace session
    // (resets it to Ready so the tool's CollectTrace fails cleanly), and release resources.
    if (iter_status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
      fprintf(stderr,
              "[CLR-Ctrl] CollectSqttResults: SQTT buffer overflowed (trace does not fit in "
              "%zu bytes) — aborting capture, no .rgp will be produced. Reduce the traced "
              "workload or increase the trace memory limit.\n",
              allocated_size);
      // Keep sqtt_output_size_ correct for FreeSqttResources() (iterate_data may have
      // clobbered it via profile write-back; see the snapshot note above).
      sqtt_output_size_ = allocated_size;
      FreeSqttResources();
      sqtt_state_ = SqttState::Idle;
      if (roc_trace_session_ != nullptr) {
        const bool canceled = roc_trace_session_->CancelTrace();
        fprintf(stderr,
                "[CLR-Ctrl] CollectSqttResults: CancelTrace returned %s, session state=%d\n",
                canceled ? "true" : "false",
                static_cast<int>(roc_trace_session_->GetState()));
      }
      return;
    }
  }

  // Compute the actual data extent from per-SE entries: max(offset + size).
  // This avoids relying on sqtt_output_size_ which may be corrupted after EndSqttTrace
  // by the aqlprofile runtime writing a packed GPU descriptor back into the profile struct.
  size_t data_extent = 0;
  for (const auto& e : iter_ctx.entries) {
    data_extent = std::max(data_extent, e.offset + e.size);
  }

  // Use data_extent if valid; fall back to the snapshotted allocated_size only if
  // iterate_data returned nothing (unexpected — means no SQTT data was captured).
  const size_t copy_size = (data_extent > 0 && data_extent <= allocated_size)
                           ? data_extent : allocated_size;
  // Restore sqtt_output_size_ to the correct allocated value so FreeSqttResources
  // passes the right size to hostFree.
  sqtt_output_size_ = allocated_size;

  fprintf(stderr, "[CLR-Ctrl] CollectSqttResults: %zu SE entries, extent=%zu copy_size=%zu\n",
          iter_ctx.entries.size(), data_extent, copy_size);

  if (copy_size == 0) {
    FreeSqttResources();
    sqtt_state_ = SqttState::Idle;
    return;
  }

  void* host_buf = device_->hostAlloc(copy_size, /*alignment=*/4096,
                                      Device::MemorySegment::kAtomics);
  if (host_buf != nullptr) {
    Hsa::memory_copy(host_buf, sqtt_output_, copy_size);

    // If iterate_data yielded no per-SE entries treat the whole buffer as one SE.  This is a
    // degraded fallback, not a normal path: we expect one entry per captured SE, so reaching
    // here means every SE but this synthetic one was lost.
    if (iter_ctx.entries.empty()) {
      fprintf(stderr, "[CLR-Ctrl] CollectSqttResults: WARNING no per-SE entries from"
              " iterate_data (capture mask 0x%x); emitting a single synthetic SE0 chunk\n",
              CaptureSeMask());
      iter_ctx.entries.push_back({0u, 0, copy_size});
    }

    // Legacy RGP path: build a complete .rgp file blob and stream to the tool.
    // Skip when uber trace session is active — it handles delivery via RDF chunks.
    if (rgp_server_ != nullptr && roc_trace_session_ == nullptr) {
      std::vector<uint8_t> blob = BuildRgpFileBlob(device_, host_buf, iter_ctx.entries);
      rgp_server_->WriteTraceData(blob.data(), blob.size());
    }

    // UberTrace path: write one "SqttData" RDF chunk per shader engine, each with a
    // SqttDataHeader chunk-header.  Mirrors GpuPerfExperimentTraceSource::WriteSqttDataChunks().
    if (roc_trace_session_ != nullptr) {
      // Chunk identifier: "SqttData" (16 bytes, NUL-padded).
      static const char kSqttChunkId[kRdfIdentifierSize] = "SqttData";
      // Version 5 matches SqttDataChunkVersion in PAL's gpuPerfExperimentTraceSource.h.
      static constexpr uint32_t kSqttDataChunkVersion = 5;

      const device::Info& di = device_->info();
      const uint32_t gfx_maj = device_->isa().versionMajor();
      const uint32_t gfx_min = device_->isa().versionMinor();
      const uint32_t sqtt_ver =
          static_cast<uint32_t>(RgpFile::GfxVerToSqttVersion(gfx_maj, gfx_min));

      const uint32_t detail_mask = DetailSeMask();

      for (const SeEntry& se : iter_ctx.entries) {
        // SqttDataHeader: mirrors PAL's sqttDataHeader initialiser in WriteSqttDataChunks().
        struct SqttDataHeader {
          uint32_t pciId;
          uint32_t shaderEngine;
          uint32_t sqttVersion;
          uint32_t instrumentationVersionSpec;
          uint32_t instrumentationVersionApi;
          uint32_t wgpIndex;
          uint64_t traceBufferSize;
          uint32_t instructionTimingEnabled : 1;
          uint32_t execPopTokensEnabled     : 1;
          uint32_t reserved                 : 30;
        };

        // Per-SE, exactly as PAL computes it (gpuPerfExperimentTraceSource.cpp:
        // enableInstructionTokens && TestSeMask(seMask, traceInfo.shaderEngine)).  It must match
        // the stream this SE actually produced: RGP ORs each chunk's bit into
        // instruction_trace_params.shader_engine_mask and then resolves instruction timing
        // against the FIRST set SE, discarding Inst/Issue/NewPc tokens from any other SE.  An SE
        // advertising detail it does not carry makes RGP look for data that is not there.
        const bool instr_enabled = ((detail_mask >> se.se_index) & 1u) != 0;

        SqttDataHeader hdr = {};
        hdr.pciId                     = RgpFile::MakeDevDriverPciId(di);
        hdr.shaderEngine              = se.se_index;
        hdr.sqttVersion               = sqtt_ver;
        hdr.instrumentationVersionSpec = 1;  // instrumentation spec version (API-agnostic)
        hdr.instrumentationVersionApi  = 0;  // API-specific version (OpenCL = 0)
        // Detail WGP for this SE. Must equal the SQTT header token's detail_wgp_id, which the
        // hardware echoes from SQ_THREAD_TRACE_MASK.WGP_SEL; aqlprofile programs that from its
        // targetCu, which we leave at the default 0 (RGP asserts the two agree).
        hdr.wgpIndex                  = 0;
        // PER-SE allocation, not the total (PAL: traceInfo.bufferSize = seLayout.dataSize).
        // Detailed SEs get the 4x slice, lightweight SEs 1x -- the same weighting aqlprofile
        // used to carve the buffer. Writing the total makes each SE advertise a >512MB buffer,
        // which RGP rejects as malformed.
        hdr.traceBufferSize           = PerSeCapacityBytes(se.se_index);
        hdr.instructionTimingEnabled  = instr_enabled ? 1u : 0u;
        hdr.execPopTokensEnabled      = 0;

        const uint8_t* se_data = static_cast<const uint8_t*>(host_buf) + se.offset;
        roc_trace_session_->WriteDataChunk(kSqttChunkId, kSqttDataChunkVersion,
                                           &hdr, sizeof(hdr),
                                           se_data, se.size);
      }

      // Write "ApiInfo" RDF chunk so RGP can identify the API type.
      // The RDF format uses different numeric values than the legacy .rgp format:
      //   kOpenCl = 6, kHip = 8  (matches RgpRdfTraceApiType in rgp_rdf_chunks.h).
      // Without this chunk RGP's RDF loader never sets api_type and displays "Unknown".
      // Mirrors PAL's ApiInfoTraceSource::OnTraceFinished() → WriteDataChunk("ApiInfo").
      static const char kApiInfoChunkId[kRdfIdentifierSize] = "ApiInfo";
      static constexpr uint32_t kApiInfoChunkVersion = 2;  // TraceChunk::ApiChunkVersion
      struct RdfApiInfo {
        uint32_t api_type;           // RgpRdfTraceApiType
        uint16_t api_version_major;
        uint16_t api_version_minor;
      };
      // RDF ApiType values: kOpenCl=6, kHip=8 (matches RgpRdfTraceApiType).
      static constexpr uint32_t kRdfApiTypeOpenCl = 6;
      static constexpr uint32_t kRdfApiTypeHip    = 8;
      RdfApiInfo api_info = {};
      api_info.api_type          = amd::IS_HIP ? kRdfApiTypeHip : kRdfApiTypeOpenCl;
      api_info.api_version_major = 0;
      api_info.api_version_minor = 0;
      roc_trace_session_->WriteDataChunk(kApiInfoChunkId, kApiInfoChunkVersion,
                                         nullptr, 0,
                                         &api_info, sizeof(api_info));

      // Write "AsicInfo" RDF chunk — mandatory for RGP to open the file.
      // Mirrors PAL's AsicInfoTraceSource::OnTraceFinished() → WriteDataChunk("AsicInfo").
      // Layout must match TraceChunk::AsicInfo in pal/src/gpuUtil/asicInfoTraceSource.h exactly.
      // Version 3 matches AsicInfoChunkVersion in that header.
      {
        static const char kAsicInfoChunkId[kRdfIdentifierSize] = "AsicInfo";
        static constexpr uint32_t kAsicInfoChunkVersion = 3;

        // Mirror of TraceChunk::AsicInfo.  Explicit _pad fields reproduce the implicit
        // padding the compiler inserts in the PAL struct so both sides agree on layout.
        struct RdfAsicInfo {
          uint32_t pciId;
          uint32_t _pad0;                    // align uint64 fields to 8 bytes
          uint64_t shaderCoreClockFrequency;
          uint64_t memoryClockFrequency;
          uint64_t gpuTimestampFrequency;
          uint64_t maxShaderCoreClock;
          uint64_t maxMemoryClock;
          int32_t  deviceId;
          int32_t  deviceRevisionId;
          int32_t  vgprsPerSimd;
          int32_t  sgprsPerSimd;
          int32_t  shaderEngines;
          int32_t  computeUnitPerShaderEngine;
          int32_t  simdPerComputeUnit;
          int32_t  wavefrontsPerSimd;
          int32_t  minimumVgprAlloc;
          int32_t  vgprAllocGranularity;
          int32_t  minimumSgprAlloc;
          int32_t  sgprAllocGranularity;
          int32_t  hardwareContexts;
          uint32_t gpuType;                  // TraceGpuType: Discrete=2
          struct { uint16_t major, minor, stepping; } gfxIpLevel;
          uint16_t _pad1;                    // align int32 gpuIndex to 4 bytes
          int32_t  gpuIndex;
          int32_t  ceRamSize;
          int32_t  ceRamSizeGraphics;
          int32_t  ceRamSizeCompute;
          int32_t  maxNumberOfDedicatedCus;
          uint32_t _pad2;                    // align int64 vramSize to 8 bytes
          int64_t  vramSize;
          int32_t  vramBusWidth;
          int32_t  l2CacheSize;
          int32_t  l1CacheSize;
          int32_t  ldsSize;
          char     gpuName[256];
          float    aluPerClock;
          float    texturePerClock;
          float    primsPerClock;
          float    pixelsPerClock;
          uint32_t memoryOpsPerClock;
          uint32_t memoryChipType;           // TraceMemoryType: Hbm2=10
          uint32_t ldsGranularity;
          uint16_t cuMask[32][2];
          uint32_t pixelPackerMask[4];
          uint32_t gl1CacheSize;
          uint32_t instCacheSize;
          uint32_t scalarCacheSize;
          uint32_t mallCacheSize;
        };
        static_assert(sizeof(RdfAsicInfo) == 608,
                      "RdfAsicInfo size mismatch with TraceChunk::AsicInfo");

        uint64_t ai_ts_freq = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY),
                            &ai_ts_freq);
        uint32_t ai_mem_width = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_WIDTH),
                            &ai_mem_width);
        uint32_t ai_max_waves = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU),
                            &ai_max_waves);
        uint32_t ai_sa_per_se = 1;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ARRAYS_PER_SE),
                            &ai_sa_per_se);
        if (ai_sa_per_se < 1) ai_sa_per_se = 1;
        // Physical topology from HSA, for the same reason as the AsicInfo path above: RGP/PAL
        // describe the ASIC physically, while rocdevice.cpp mutates device::Info for WGP mode.
        // num_se is likewise the physical chip total, not the captured-SE count.
        uint32_t ai_phys_simd_per_cu = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU),
                            &ai_phys_simd_per_cu);
        uint32_t ai_phys_se = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SHADER_ENGINES),
                            &ai_phys_se);
        uint32_t ai_phys_cu_total = 0;
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                            &ai_phys_cu_total);
        // Cache sizes, indexed [CacheLevel-1].  Only [2] (L3 = MALL / Infinity Cache) is used;
        // see the matching comment in BuildRgpFileBlob.  Base HSA enum, so no cast.
        uint32_t ai_cache_sizes[4] = {};
        Hsa::agent_get_info(device_->getBackendDevice(), HSA_AGENT_INFO_CACHE_SIZE, ai_cache_sizes);
        uint8_t ai_mem_props[8] = {};
        Hsa::agent_get_info(device_->getBackendDevice(),
                            static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_PROPERTIES),
                            ai_mem_props);
        const bool ai_is_apu = (ai_mem_props[0] & HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU) != 0;

        const device::Info& ai_di    = device_->info();
        const amd::Isa&     ai_isa   = device_->isa();
        const uint32_t ai_gfx_maj    = ai_isa.versionMajor();
        const uint32_t ai_gfx_min    = ai_isa.versionMinor();
        // Shader-engine count is the PHYSICAL chip total (not the number of captured SEs).
        const int32_t  ai_se_count   = static_cast<int32_t>(ai_phys_se > 0 ? ai_phys_se : 1u);
        const uint64_t ai_engine_mhz = ai_di.maxEngineClockFrequency_;
        const uint64_t ai_mem_mhz    = ai_di.maxMemoryClockFrequency_;
        // Physical CU layout RGP/PAL expect, taken straight from HSA (raw, WGP-independent).
        const uint32_t ai_phys_cu     = (ai_phys_cu_total > 0) ? ai_phys_cu_total : ai_di.maxComputeUnits_;
        const uint32_t ai_simd_per_cu = (ai_phys_simd_per_cu > 0) ? ai_phys_simd_per_cu : ai_di.simdPerCU_;
        const uint32_t ai_wpsimd     = (ai_simd_per_cu > 0)
                                       ? (ai_max_waves / ai_simd_per_cu) : ai_max_waves;
        const int32_t  ai_sgprs      = (ai_gfx_maj >= 10) ? static_cast<int32_t>(ai_wpsimd * 128u)
                                                          : static_cast<int32_t>(ai_di.sgprsPerSimd_);
        const uint32_t ai_cu_per_sa  = (ai_se_count > 0 && ai_sa_per_se > 0)
                                       ? (ai_phys_cu / (static_cast<uint32_t>(ai_se_count)
                                                        * ai_sa_per_se)) : 0;
        const uint16_t ai_cu_mask    = (ai_cu_per_sa >= 16) ? 0xFFFFu
                                     : (ai_cu_per_sa > 0)
                                       ? static_cast<uint16_t>((1u << ai_cu_per_sa) - 1u) : 0u;

        RdfAsicInfo ai = {};
        // pciId is the DevDriver GPU identifier, not the PCI device ID: function | device<<8 |
        // bus<<16 (union PciId, pal/inc/core/palPlatform.h:80).  The PCI device ID goes in
        // deviceId below.
        ai.pciId                      = RgpFile::MakeDevDriverPciId(ai_di);
        ai.shaderCoreClockFrequency   = ai_engine_mhz * 1000000ULL;
        ai.memoryClockFrequency       = ai_mem_mhz    * 1000000ULL;
        ai.gpuTimestampFrequency      = ai_ts_freq;
        ai.maxShaderCoreClock         = ai_engine_mhz * 1000000ULL;
        ai.maxMemoryClock             = ai_mem_mhz    * 1000000ULL;
        ai.deviceId                   = static_cast<int32_t>(ai_di.pcieDeviceId_);
        // PCI revision byte from the OS; HSA_AMD_AGENT_INFO_ASIC_REVISION is a different
        // (4-bit) quantity and cannot carry it.
        ai.deviceRevisionId           = static_cast<int32_t>(
            RgpFile::QueryPciRevisionId(ai_di.pciDomainID, ai_di.deviceTopology_.pcie.bus,
                                        ai_di.deviceTopology_.pcie.device,
                                        ai_di.deviceTopology_.pcie.function,
                                        ai_di.pcieDeviceId_));
        ai.vgprsPerSimd               = static_cast<int32_t>(ai_di.vgprsPerSimd_);
        ai.sgprsPerSimd               = ai_sgprs;
        ai.shaderEngines              = ai_se_count;
        ai.computeUnitPerShaderEngine = (ai_se_count > 0)
                                        ? static_cast<int32_t>(
                                            ai_phys_cu / static_cast<uint32_t>(ai_se_count))
                                        : 0;
        ai.simdPerComputeUnit         = static_cast<int32_t>(ai_simd_per_cu);
        ai.wavefrontsPerSimd          = static_cast<int32_t>(ai_wpsimd);
        ai.minimumVgprAlloc           = static_cast<int32_t>(ai_di.vgprAllocGranularity_);
        ai.vgprAllocGranularity       = static_cast<int32_t>(ai_di.vgprAllocGranularity_);
        ai.gpuType                    = ai_is_apu ? 1u : 2u;  // TraceGpuType Integrated / Discrete
        ai.gfxIpLevel.major           = static_cast<uint16_t>(ai_gfx_maj);
        ai.gfxIpLevel.minor           = static_cast<uint16_t>(ai_gfx_min);
        ai.gfxIpLevel.stepping        = static_cast<uint16_t>(ai_isa.versionStepping());
        ai.vramSize                   = static_cast<int64_t>(ai_di.globalMemSize_);
        ai.vramBusWidth               = static_cast<int32_t>(ai_mem_width);
        ai.l2CacheSize                = static_cast<int32_t>(ai_di.l2CacheSize_);
        ai.ldsSize                    = static_cast<int32_t>(ai_isa.localMemSizePerCU());
        strncpy(ai.gpuName, ai_di.boardName_, sizeof(ai.gpuName) - 1);
        // Caches and memory config RGP shows in its System information pane.  Only the MALL is
        // queryable; the rest come from the per-GFXIP table, as they do in PAL.
        // A zero memoryOpsPerClock makes RGP hide both the bandwidth and the memory-type rows.
        const RgpFile::AsicConstants ai_ac =
            RgpFile::GfxVerToAsicConstants(ai_gfx_maj, ai_gfx_min, ai_is_apu);
        ai.l1CacheSize                = static_cast<int32_t>(ai_ac.vectorL1CacheSizePerCu);
        ai.mallCacheSize              = ai_cache_sizes[2];
        ai.gl1CacheSize               = ai_ac.gl1CacheSizePerSa;
        ai.instCacheSize              = ai_ac.instCacheSizePerCu;
        ai.scalarCacheSize            = ai_ac.scalarCacheSizePerCu;
        ai.memoryChipType             = RgpFile::MemKindToTraceMemType(ai_ac.memKind);
        ai.memoryOpsPerClock          = ai_ac.memoryOpsPerClock;
        ai.minimumSgprAlloc           = static_cast<int32_t>(ai_ac.minSgprAlloc);
        ai.sgprAllocGranularity       = static_cast<int32_t>(ai_ac.sgprAllocGranularity);
        ai.hardwareContexts           = static_cast<int32_t>(ai_ac.hardwareContexts);
        // PAL: primsPerClock = numShaderEngines (gfx12Device.cpp:570).
        ai.primsPerClock              = static_cast<float>(ai_se_count);
        ai.ldsGranularity             = (ai_gfx_maj == 10 && ai_gfx_min >= 3) ? 1024u : 512u;
        for (uint32_t se = 0; se < static_cast<uint32_t>(ai_se_count) && se < 32u; ++se) {
          for (uint32_t sa = 0; sa < ai_sa_per_se && sa < 2u; ++sa) {
            ai.cuMask[se][sa] = ai_cu_mask;
          }
        }

        roc_trace_session_->WriteDataChunk(kAsicInfoChunkId, kAsicInfoChunkVersion,
                                           nullptr, 0,
                                           &ai, sizeof(ai));
      }

      // Harvest GPU begin/end ticks from the ProfilingSignal each PendingQueueEvent retained in
      // PostDispatch.  Like PAL, RGP expects gpuTimestamp1/2 as RAW GPU ticks in the
      // AsicInfo.gpuTimestampFrequency domain — the same domain the SQTT tokens use.
      // hsa_amd_profiling_get_dispatch_time would translate them to nanoseconds, which RGP then
      // re-scales by that frequency, so read amd_signal_t.start_ts/end_ts directly instead.
      // CacheTimingData() is still called first: it is what waits for the signal to complete,
      // guaranteeing the HW has written the ticks before we read them.
      {
        const hsa_agent_t harvest_agent = device_->getBackendDevice();
        for (PendingQueueEvent& pqe : pending_queue_events_) {
          if (pqe.profilingSignal != nullptr) {
            pqe.profilingSignal->CacheTimingData(harvest_agent);  // waits for completion
            const amd_signal_t* amd_sig =
                reinterpret_cast<const amd_signal_t*>(pqe.profilingSignal->signal_.handle);
            if (amd_sig != nullptr) {
              pqe.gpuTimestamp1 = amd_sig->start_ts;  // raw GPU ticks (100 MHz domain)
              pqe.gpuTimestamp2 = amd_sig->end_ts;
            }
          }
        }
      }

      // Write "ClockCalibration" RDF chunk — provides a CPU/GPU timestamp pair for
      // timeline correlation.  Mirrors PAL's ClockCalibrationTraceSource::OnTraceFinished().
      // The chunk ID is exactly 16 bytes with no null terminator.
      // Version 2 matches ClockCalibChunkVersion in pal/src/gpuUtil/clockCalibTraceSource.h.
      {
        static const char kClockCalibChunkId[kRdfIdentifierSize] =
            {'C','l','o','c','k','C','a','l','i','b','r','a','t','i','o','n'};
        static constexpr uint32_t kClockCalibChunkVersion = 2;

        // Mirror of TraceChunkClockCalibration in clockCalibTraceSource.h.
        struct RdfClockCalib {
          uint32_t pciId;
          // 4 bytes implicit padding (uint64 alignment)
          uint64_t cpuTimestamp;
          uint64_t gpuTimestamp;
        };
        static_assert(sizeof(RdfClockCalib) == 24,
                      "RdfClockCalib size mismatch with TraceChunkClockCalibration");

        RdfClockCalib cc = {};
        cc.pciId        = RgpFile::MakeDevDriverPciId(device_->info());
        cc.cpuTimestamp = GetSystemTimestamp();  // fallback if no GPU tick harvested
        cc.gpuTimestamp = 0;
        // Anchor on the first dispatch that produced a valid GPU tick: pair its CPU
        // timestamp (recorded in PreDispatch) with its GPU start tick. Both are in the
        // HSA system-time domain, so the pair is self-consistent for RGP correlation.
        for (const PendingQueueEvent& pqe : pending_queue_events_) {
          if (pqe.gpuTimestamp1 != 0) {
            cc.cpuTimestamp = pqe.cpuTimestamp;
            cc.gpuTimestamp = pqe.gpuTimestamp1;
            break;
          }
        }

        roc_trace_session_->WriteDataChunk(kClockCalibChunkId, kClockCalibChunkVersion,
                                           nullptr, 0,
                                           &cc, sizeof(cc));
      }

      // Write "TraceConfig" RDF chunk — mandatory for RGP to open the file.
      // Contains a JSON string describing the trace controller configuration.
      // Mirrors PAL's TraceConfigTraceSource::OnTraceFinished() → WriteDataChunk("TraceConfig").
      // Version 1 matches the only accepted version in rgp_rdf_file_loader.cpp.
      {
        static const char kTraceConfigChunkId[kRdfIdentifierSize] = "TraceConfig";
        // Minimal valid JSON: controller "renderop" (HIP/OpenCL compute path) with
        // renderOpMode "dispatch".  RGP's GetProfileConfig() requires both fields.
        static const char kTraceConfigJson[] =
            R"({"controller":{"name":"renderop","config":{"renderOpMode":"dispatch"}}})";
        roc_trace_session_->WriteDataChunk(kTraceConfigChunkId, 1,
                                           nullptr, 0,
                                           kTraceConfigJson,
                                           sizeof(kTraceConfigJson) - 1);  // exclude NUL
      }

      // Write "QueueInfo" and "QueueEvent" RDF chunks — both mandatory for RGP.
      // RGP uses GetChunkCount() (not just ContainsChunk) for these chunks and iterates
      // over each instance reading one struct per chunk.  Writing a 0-byte chunk creates
      // one instance whose data is uninitialized, causing the queue_id lookup to fail
      // with kRgpErrorMalformedData.  We must write one properly-initialized entry each:
      //   QueueInfo:  describes the HSA compute queue (queue_id=0, Compute engine).
      //   QueueEvent: one CmdBufSubmit record referencing queue_id=0.
      // The HIP path has no GPU-side queue semaphore timestamps; gpu_timestamp_* are 0.
      {
        static const char kQueueInfoChunkId[kRdfIdentifierSize]  = "QueueInfo";
        static const char kQueueEventChunkId[kRdfIdentifierSize] = "QueueEvent";
        const uint32_t qi_pci_id = RgpFile::MakeDevDriverPciId(device_->info());

        // One QueueInfo entry: compute queue, queue_id=0 (no OS context).
        struct RdfQueueInfo {
          uint32_t pciId;
          uint32_t _pad;       // align uint64 queue_id
          uint64_t queueId;
          uint64_t queueContext;
          uint8_t  queueType;  // RgpRdfQueueType::kCompute = 2
          uint8_t  engineType; // RgpRdfHwEngineType::kCompute = 2
        };
        static_assert(sizeof(RdfQueueInfo) == 32, "RdfQueueInfo size mismatch");
        const RdfQueueInfo qi = { qi_pci_id, 0, /*queueId=*/0, /*ctx=*/0, 2, 2 };
        roc_trace_session_->WriteDataChunk(kQueueInfoChunkId, 1,
                                           nullptr, 0, &qi, sizeof(qi));

        // One QueueEvent chunk per dispatch — RGP iterates by chunk index
        // (GetChunkCount + ReadChunkDataToBuffer(id, i, &record)), so each dispatch
        // must be its own chunk.  gpu_timestamp_* = 0 (no HW timestamps in HIP path).
        struct RdfQueueEvent {
          uint32_t pciId;
          uint32_t _pad;        // align uint64 queue_id
          uint64_t queueId;
          uint32_t eventType;   // RgpRdfQueueEventType::kCmdBufSubmit = 0
          uint32_t sqttCmdBufId;
          uint64_t frameIndex;
          uint32_t submitSubIndex;
          uint32_t _pad2;
          uint64_t apiEventId;
          uint64_t cpuTimestamp;
          uint64_t gpuTimestamp1;
          uint64_t gpuTimestamp2;
        };
        static_assert(sizeof(RdfQueueEvent) == 72, "RdfQueueEvent size mismatch");

        if (pending_queue_events_.empty()) {
          // Fallback: at least one entry so RGP doesn't reject the file.
          const RdfQueueEvent qe = { qi_pci_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
          roc_trace_session_->WriteDataChunk(kQueueEventChunkId, 1,
                                             nullptr, 0, &qe, sizeof(qe));
        } else {
          for (PendingQueueEvent& pqe : pending_queue_events_) {
            RdfQueueEvent qe = {};
            qe.pciId         = qi_pci_id;
            qe.queueId       = 0;
            qe.eventType     = 0;  // kCmdBufSubmit
            qe.sqttCmdBufId  = pqe.sqttCmdBufId;
            qe.frameIndex    = 0;
            qe.submitSubIndex= pqe.submitSubIndex;
            qe.apiEventId    = pqe.apiEventId;
            qe.cpuTimestamp  = pqe.cpuTimestamp;
            // GPU begin/end ticks harvested above. Zero when no timing signal was attached
            // or the ticks were invalid — RGP simply draws a zero-length bar in that case.
            qe.gpuTimestamp1 = pqe.gpuTimestamp1;
            qe.gpuTimestamp2 = pqe.gpuTimestamp2;
            roc_trace_session_->WriteDataChunk(kQueueEventChunkId, 1,
                                               nullptr, 0, &qe, sizeof(qe));
            // Release the retained dispatch signal now that its ticks are written.
            if (pqe.profilingSignal != nullptr) {
              pqe.profilingSignal->release();
              pqe.profilingSignal = nullptr;
            }
          }
          pending_queue_events_.clear();
        }
      }
    }

    device_->hostFree(host_buf, copy_size);
  }

  // Write all buffered ELF data (CodeObject + PsoCorrelation) and COLoadEvent entries.
  // Programs are loaded before the trace starts so these are deferred to here.
  // Must happen before EndTrace() seals the session.
  FlushPendingTraceData();

  // Free device-side SQTT buffers now — all SDMA copies from sqtt_output_ are done.
  // sqtt_output_ is no longer referenced after this point.
  FreeSqttResources();
  sqtt_state_ = SqttState::Idle;

  // Signal the UberTrace RPC layer that data is ready for CollectTrace().
  // Placed AFTER hostFree and FreeSqttResources so that state=Completed is only visible
  // to the polling thread once the SDMA copy and all RDF chunk writes are fully committed.
  if (roc_trace_session_ != nullptr) {
    const bool ended = roc_trace_session_->EndTrace();
    fprintf(stderr, "[CLR-Ctrl] CollectSqttResults: EndTrace returned %s, session state=%d\n",
            ended ? "true" : "false",
            static_cast<int>(roc_trace_session_->GetState()));
  }
}

// ================================================================================================
void RocUberTraceCaptureMgr::FreeSqttResources() {
  if (sqtt_cmd_buf_ != nullptr) {
    // Command buffer was allocated with hostAlloc (fine-grained system memory).
    device_->hostFree(sqtt_cmd_buf_, sqtt_cmd_buf_size_);
    sqtt_cmd_buf_      = nullptr;
    sqtt_cmd_buf_size_ = 0;
  }
  if (marker_cmd_buf_ != nullptr) {
    device_->hostFree(marker_cmd_buf_, kMarkerRingSize * kMarkerSlotBytes);
    marker_cmd_buf_ = nullptr;
  }
  if (sqtt_output_ != nullptr) {
    // Output buffer may be device-local (VRAM) or host fallback — hostFree() calls
    // Hsa::memory_pool_free() which works for both HSA pool types.
    device_->hostFree(sqtt_output_, sqtt_output_size_);
    sqtt_output_      = nullptr;
    sqtt_output_size_ = 0;
  }
  sqtt_profile_.command_buffer = {};
  sqtt_profile_.output_buffer  = {};
  trace_gpu_ = nullptr;
  // Release any dispatch signals still retained in pending events (e.g. on the abort path
  // where CollectSqttResults never ran to release them). Normal finish already cleared the
  // vector, so this loop is a no-op there.
  for (PendingQueueEvent& pqe : pending_queue_events_) {
    if (pqe.profilingSignal != nullptr) {
      pqe.profilingSignal->release();
      pqe.profilingSignal = nullptr;
    }
  }
  pending_queue_events_.clear();
}

// ================================================================================================
// PreDispatch: called before every kernel submission.
// Drives the SQTT hardware capture state machine (UberTrace-driven) and writes SQTT
// correlation markers into the HSA queue when capture is active.
void RocUberTraceCaptureMgr::PreDispatch(VirtualGPU* gpu, const Kernel& kernel, size_t x,
                                         size_t y, size_t z) {
  WaitForDriverResume();

  // ── SQTT state machine ────────────────────────────────────────────────────────────────────
  // Entry point 1: UberTrace RPC path — OnTraceRequested() already set sqtt_state_ = Preparing.
  // Entry point 2: legacy RGP protocol — tool called EnableProfilingRequest; poll IsTracePending().
  if (sqtt_state_ == SqttState::Idle && rgp_server_ != nullptr && rgp_server_->IsTracePending()) {
    // Read trace parameters and enter Preparing state (mirrors PAL's PrepareRGPTrace).
    const auto params         = rgp_server_->QueryTraceParameters();
    num_prep_frames_          = (params.numPreparationFrames > 0) ? params.numPreparationFrames : 2;
    const uint32_t mb         = (params.gpuMemoryLimitInMb > 0) ? (params.gpuMemoryLimitInMb / 2) : 4;
    sqtt_output_size_         = static_cast<size_t>(mb) * 1024u * 1024u;
    sqtt_memory_limit_mb_     = mb;
    sqtt_se_mask_             = params.seMask;
    sqtt_instruction_tokens_  = (params.flags.enableInstructionTokens != 0);
    sqtt_capture_code_objects_= (params.flags.captureDriverCodeObjects != 0);
    capture_index_mode_       = (params.captureMode ==
                                 DevDriver::RGPProtocol::CaptureTriggerMode::Index);
    capture_start_index_      = capture_index_mode_ ? params.captureStartIndex : 0;
    capture_stop_index_       = capture_index_mode_ ? params.captureStopIndex  : 0;
    prep_disp_count_          = 0;
    sqtt_state_               = SqttState::Preparing;
  }

  // Count prep dispatches, then begin SQTT hardware capture.
  // In Index mode, prep counting deferred until captureStartIndex is reached.
  if (sqtt_state_ == SqttState::Preparing) {
    if (!capture_index_mode_ || global_disp_count_ >= capture_start_index_) {
      if (++prep_disp_count_ >= num_prep_frames_) {
        BeginSqttTrace(gpu);  // advances sqtt_state_ to Running, sets trace_running_
      }
    }
  }

  if (IsTraceRunning()) {
    RgpSqttMarkerEventType apiEvent = RgpSqttMarkerEventType::CmdNDRangeKernel;

    if (kernel.isInternalKernel()) {
      static constexpr RgpSqttMarkerEventType kBlitApiEvents[KernelBlitManager::BlitTotal] = {
          RgpSqttMarkerEventType::CmdCopyImage,
          RgpSqttMarkerEventType::CmdCopyImage,
          RgpSqttMarkerEventType::CmdCopyImageToBuffer,
          RgpSqttMarkerEventType::CmdCopyBufferToImage,
          RgpSqttMarkerEventType::CmdCopyBuffer,
          RgpSqttMarkerEventType::CmdCopyBuffer,
          RgpSqttMarkerEventType::CmdCopyBuffer,
          RgpSqttMarkerEventType::CmdCopyBuffer,
          RgpSqttMarkerEventType::CmdFillBuffer,
          RgpSqttMarkerEventType::CmdFillImage,
          RgpSqttMarkerEventType::CmdScheduler,
      };
      for (uint32_t i = 0; i < KernelBlitManager::BlitTotal; ++i) {
        if (kernel.name().compare(BlitName[i]) == 0) {
          apiEvent = kBlitApiEvents[i];
          break;
        }
      }
    }

    // Diagnostic: log every dispatch that lands inside the SQTT window.
    fprintf(stderr,
            "[CLR-DIAGPD] disp=%llu event_id=%u name=%s internal=%d apiHash=0x%llx "
            "apiEvent=%d grid=(%zu,%zu,%zu)\n",
            static_cast<unsigned long long>(global_disp_count_),
            static_cast<unsigned>(current_event_id_), kernel.name().c_str(),
            static_cast<int>(kernel.isInternalKernel()),
            static_cast<unsigned long long>(kernel.ApiHash()), static_cast<int>(apiEvent), x, y, z);

    // Claim this dispatch's command-buffer id before any marker is written — CbStart,
    // BindPipeline, Event and CbEnd must all carry the same one, and so must the
    // QueueEvent record below.  Wrap to 1: 0 means "no command buffer" to RGP.
    current_cmd_buf_id_ = cmd_buf_id_++ & kCbIdMask;
    if ((cmd_buf_id_ & kCbIdMask) == 0) {
      cmd_buf_id_ = 1;
    }

    WriteCbStartMarker(gpu);
    WriteComputeBindMarker(gpu, kernel.ApiHash());
    WriteUserEventMarker(gpu, RgpSqttMarkerUserEventObjectName, kernel.name());
    WriteEventWithDimsMarker(gpu, apiEvent, static_cast<uint32_t>(x), static_cast<uint32_t>(y),
                             static_cast<uint32_t>(z));
    WriteCbEndMarker(gpu);

    // Record a QueueEvent for this dispatch.  RGP reads one QueueEvent chunk per dispatch
    // (GetChunkCount + indexed ReadChunkDataToBuffer), so we accumulate here and write
    // one chunk per entry in CollectSqttResults.
    // current_event_id_ was just incremented by WriteEventWithDimsMarker(); subtract 1 to
    // get the cmdID that was written into the Event marker for this dispatch.
    PendingQueueEvent qe = {};
    qe.cpuTimestamp   = GetSystemTimestamp();
    // Must equal this dispatch's CbStart cbID — that pairing is how RGP's Queue Timing view
    // ties a submit record to its SQTT command buffer.
    qe.sqttCmdBufId   = current_cmd_buf_id_;
    qe.submitSubIndex = 0;
    qe.apiEventId     = current_event_id_ - 1;
    pending_queue_events_.push_back(qe);
  }

  global_disp_count_++;
}

// ================================================================================================
// PostDispatch: advance the SQTT capture state machine after each dispatch.
//
// Three stop paths:
//  1. pending_abort_ — set by OnTraceCanceled() on the RPC thread; triggers aborted finish.
//  2. Index mode auto-stop — when global_disp_count_ reaches captureStopIndex, finish normally.
//  3. Legacy RGP path auto-stop — after one capture dispatch, mirrors PAL's one-frame capture.
//     UberTrace path (roc_trace_session_ != nullptr, non-index) relies on CancelTrace() instead.
void RocUberTraceCaptureMgr::PostDispatch(VirtualGPU* gpu) {
  if (sqtt_state_ != SqttState::Running) return;

  // Retain this dispatch's timing signal so we can harvest GPU begin/end ticks later in
  // CollectSqttResults. PreDispatch pushed the matching PendingQueueEvent, so back() is the
  // current dispatch. GetLastSignal() is the signal just attached by the kernel dispatch
  // (ActiveSignal ran in dispatchAqlPacket). ts_ != nullptr confirms a timing signal was
  // attached (Step 1's forced profiling). Must run before the auto-stop paths below, which
  // can call FinishRGPTrace -> CollectSqttResults within this same call for the last dispatch.
  if (!pending_queue_events_.empty()) {
    ProfilingSignal* sig = gpu->Barriers().GetLastSignal();
    if (sig != nullptr && sig->ts_ != nullptr) {
      sig->retain();
      pending_queue_events_.back().profilingSignal = sig;
    }
  }

  // Close this dispatch out in the SQTT stream.  This is the token RGP counts to move from
  // one event to the next when it attributes wavefronts, so it has to be emitted after the
  // dispatch and before the stop paths below — otherwise the capture's last dispatch would
  // lose its separator.  See WriteThreadTraceMarkerEvent().
  WriteThreadTraceMarkerEvent(gpu);

  // RPC-driven abort (tool called CancelTrace() — deferred from the RPC thread).
  if (pending_abort_.load(std::memory_order_acquire)) {
    pending_abort_.store(false, std::memory_order_relaxed);
    FinishRGPTrace(gpu, /*aborted=*/true);
    return;
  }

  // Dispatch-count auto-stop: used by both index-mode and relative-mode ubertrace captures.
  // capture_stop_index_ is set to (captureStartIndex + numPrep + captureDispatchCount) for
  // index mode, or to (global_disp_count_at_start + captureDispatchCount) for relative mode
  // (set in BeginSqttTrace when capture starts).  0 means unlimited — tool calls CancelTrace.
  if (capture_stop_index_ != 0 && global_disp_count_ >= capture_stop_index_) {
    FinishRGPTrace(gpu, /*aborted=*/false);
    return;
  }

  // Legacy RGP auto-stop: when not using ubertrace dispatch count and the trace was started
  // via the legacy IsTracePending() path, finish after one capture dispatch — mirrors PAL's
  // one-frame capture boundary.
  if (capture_stop_index_ == 0 && rgp_server_ != nullptr && rgp_server_->IsTraceRunning()) {
    FinishRGPTrace(gpu, /*aborted=*/false);
  }
}

// ================================================================================================
// FinishRGPTrace: called when the tool wants to end the trace (either normally or aborted).
// Stops SQTT hardware, reads back the data, writes the RDF chunk, and advances the session.
void RocUberTraceCaptureMgr::FinishRGPTrace(VirtualGPU* gpu, bool aborted) {
  if (aborted) {
    // Abort: stop hardware if running, discard data, reset state.
    if (sqtt_state_ == SqttState::Running) {
      EndSqttTrace(gpu);
    }
    if (rgp_server_ != nullptr && rgp_server_->IsTraceRunning()) {
      rgp_server_->AbortTrace();  // notifies tool (legacy RGP path only)
    }
    if (roc_trace_session_ != nullptr) {
      roc_trace_session_->CancelTrace();
    }
    FreeSqttResources();
    sqtt_state_    = SqttState::Idle;
    trace_running_ = false;
    return;
  }

  // Normal finish: stop SQTT, collect results, notify tool via RGP server.
  if (sqtt_state_ == SqttState::Running) {
    EndSqttTrace(gpu);
  }
  if (sqtt_state_ == SqttState::WaitingForResults) {
    CollectSqttResults(gpu);  // writes RDF chunk and calls roc_trace_session_->EndTrace()
    // Close the DevDriver RGP session regardless of which delivery path was used.
    // The legacy RGP condition (roc_trace_session_ == nullptr) was previously guarding
    // this, leaving the RGP server stuck in TraceRunning in the UberTrace path — the
    // tool waits for this session closure before writing the output file.
    if (rgp_server_ != nullptr && rgp_server_->IsTraceRunning()) {
      rgp_server_->EndTrace();
    }
  }
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteBarrierStartMarker(const VirtualGPU* gpu,
                                                     uint32_t reason) const {
  if (!IsTraceRunning()) {
    return;
  }

  std::lock_guard<std::mutex> traceLock(trace_mutex_);

  RgpSqttMarkerBarrierStart marker = {};
  marker.identifier = RgpSqttMarkerIdentifierBarrierStart;
  marker.extDwords  = 0;
  marker.internal = true;
  marker.driverReason = reason;

  WriteMarker(gpu, &marker, sizeof(marker));
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteBarrierEndMarker(const VirtualGPU* gpu) const {
  if (!IsTraceRunning()) {
    return;
  }

  std::lock_guard<std::mutex> traceLock(trace_mutex_);

  RgpSqttMarkerBarrierEnd marker = {};
  marker.identifier = RgpSqttMarkerIdentifierBarrierEnd;
  marker.extDwords  = 0;

  WriteMarker(gpu, &marker, sizeof(marker));
}

// ================================================================================================
bool RocUberTraceCaptureMgr::RegisterTimedQueue(uint32_t queue_id, hsa_queue_t* queue,
                                                bool* debug_vmid) const {
  *debug_vmid = false;

  if (queue == nullptr) {
    return false;
  }

  // Store the queue pointer keyed by the caller-supplied queue_id so that
  // TimedQueueSubmit() can locate the HSA queue handle when needed.
  std::lock_guard<std::mutex> lock(timed_queues_mutex_);
  timed_queues_.emplace(queue_id, queue);
  return true;
}

// ================================================================================================
bool RocUberTraceCaptureMgr::TimedQueueSubmit(hsa_queue_t* /*queue*/, uint64_t /*cmd_id*/,
                                              hsa_signal_t /*completion_signal*/) const {
  // HSA does not expose a direct equivalent of PAL's QueueTimingsTraceSource::TimedSubmit().
  // Return false so the caller falls back to its normal HSA packet-ring submission path.
  // Queue timing data will be correlated via the SQTT timestamp stream instead.
  return false;
}

// ================================================================================================
uint64_t RocUberTraceCaptureMgr::AddElfBinary(const void* /*exe_binary*/, size_t /*exe_binary_size*/,
                                              const void* elf_binary, size_t elf_binary_size,
                                              uint64_t /*gpu_addr*/) {
  if (elf_binary == nullptr || elf_binary_size == 0) return 0;

  // Compute stable hash of the device ELF — used as apiPsoHash in SQTT PipelineBind markers,
  // as code_object_hash in CodeObject/COLoadEvent chunks, and as apiPsoHash in PsoCorrelation.
  const uint64_t original_hash = Fnv1a64(elf_binary, elf_binary_size);

  // Buffer the ELF binary for deferred writing at trace-end.
  // Programs are typically loaded BEFORE the trace starts (trace_running_=false), so we
  // cannot write RDF chunks here — the RDF session is not yet open or has not started.
  // FlushPendingTraceData() writes CodeObject + PsoCorrelation when the session IS open.
  // Deduplication by hash avoids writing the same ELF twice if the program is reloaded.
  std::lock_guard<std::mutex> lk(trace_mutex_);
  const bool already_buffered = std::any_of(pending_elfs_.begin(), pending_elfs_.end(),
      [original_hash](const PendingElfData& p) { return p.original_hash == original_hash; });
  if (!already_buffered) {
    PendingElfData entry;
    entry.elf.assign(static_cast<const uint8_t*>(elf_binary),
                     static_cast<const uint8_t*>(elf_binary) + elf_binary_size);
    entry.original_hash = original_hash;
    entry.pci_id        = RgpFile::MakeDevDriverPciId(device_->info());
    pending_elfs_.push_back(std::move(entry));
    fprintf(stderr, "[CLR-Uber] AddElfBinary: buffered ELF hash=0x%llx size=%zu\n",
            static_cast<unsigned long long>(original_hash), elf_binary_size);
  }

  return original_hash;
}

// ================================================================================================
// Minimal ELF64 symbol table lookup: returns the st_value of the first symbol whose name
// matches kernel_name, or 0 if not found.  Handles both SHT_SYMTAB and SHT_DYNSYM.
// Uses only standard ELF structs from <elf.h> / the ELF spec — no external libs required.
static uint64_t FindElfSymbolValue(const void* elf_binary, size_t elf_binary_size,
                                   const char* kernel_name) {
  using namespace amd::ELFIO;
  if (elf_binary == nullptr || elf_binary_size < sizeof(Elf64_Ehdr) || kernel_name == nullptr) {
    return 0;
  }
  const uint8_t* base = static_cast<const uint8_t*>(elf_binary);
  const Elf64_Ehdr* ehdr = reinterpret_cast<const Elf64_Ehdr*>(base);

  // Validate ELF magic and 64-bit class.
  if (ehdr->e_ident[EI_MAG0] != ELFMAG0 || ehdr->e_ident[EI_MAG1] != ELFMAG1 ||
      ehdr->e_ident[EI_MAG2] != ELFMAG2 || ehdr->e_ident[EI_MAG3] != ELFMAG3 ||
      ehdr->e_ident[EI_CLASS] != ELFCLASS64) {
    return 0;
  }

  if (ehdr->e_shoff == 0 || ehdr->e_shentsize < sizeof(Elf64_Shdr)) return 0;

  // Bounds-check section header table.
  const uint64_t shdr_end = ehdr->e_shoff +
      static_cast<uint64_t>(ehdr->e_shnum) * ehdr->e_shentsize;
  if (shdr_end > elf_binary_size) return 0;

  const Elf64_Shdr* shdrs = reinterpret_cast<const Elf64_Shdr*>(base + ehdr->e_shoff);

  // Walk sections looking for SHT_SYMTAB or SHT_DYNSYM.
  for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
    const Elf64_Shdr& shdr = shdrs[i];
    if (shdr.sh_type != SHT_SYMTAB && shdr.sh_type != SHT_DYNSYM) continue;
    if (shdr.sh_entsize < sizeof(Elf64_Sym)) continue;
    if (shdr.sh_offset + shdr.sh_size > elf_binary_size) continue;
    if (shdr.sh_link >= ehdr->e_shnum) continue;

    // Associated string table section.
    const Elf64_Shdr& strtab_shdr = shdrs[shdr.sh_link];
    if (strtab_shdr.sh_offset + strtab_shdr.sh_size > elf_binary_size) continue;
    const char* strtab = reinterpret_cast<const char*>(base + strtab_shdr.sh_offset);
    const size_t strtab_size = static_cast<size_t>(strtab_shdr.sh_size);

    const Elf64_Sym* syms = reinterpret_cast<const Elf64_Sym*>(base + shdr.sh_offset);
    const uint64_t nsyms = shdr.sh_size / shdr.sh_entsize;
    const size_t kname_len = strlen(kernel_name);

    // Two-pass: prefer the ".kd" symbol (HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT
    // returns the kernel descriptor VA, so base_address must be computed against the
    // ".kd" symbol offset to get the correct code-segment load base).
    // Fall back to the bare kernel name (COv2 code objects without ".kd").
    uint64_t kd_value   = 0;
    uint64_t bare_value = 0;
    bool found_kd   = false;
    bool found_bare = false;
    for (uint64_t j = 0; j < nsyms; ++j) {
      const Elf64_Sym& sym = syms[j];
      if (sym.st_name >= strtab_size) continue;
      const char* sym_name = strtab + sym.st_name;
      if (!found_kd &&
          strncmp(sym_name, kernel_name, kname_len) == 0 &&
          strcmp(sym_name + kname_len, ".kd") == 0) {
        kd_value = sym.st_value;
        found_kd = true;
      }
      if (!found_bare && strcmp(sym_name, kernel_name) == 0) {
        bare_value = sym.st_value;
        found_bare = true;
      }
      if (found_kd && found_bare) break;
    }
    if (found_kd)   return kd_value;
    if (found_bare) return bare_value;
  }
  return 0;
}

// ================================================================================================
// Emits a COLoadEvent RDF chunk for a single kernel once its GPU VA is known.
// Called from rocprogram.cpp after HSA resolves each kernel's KERNEL_OBJECT address.
//
// base_address = kernel_gpu_va - elf_sym_value(kernel_name)
// This ensures that: base_address + elf_sym_value == kernel_gpu_va
// which is exactly what RGP's loader event address map uses to look up dispatched shaders.
void RocUberTraceCaptureMgr::AddKernelLoadEvent(uint64_t api_hash,
                                                const void* elf_binary, size_t elf_binary_size,
                                                const char* kernel_name,
                                                uint64_t kernel_gpu_va) {
  // Always accumulate regardless of trace_running_ state: PAL records code objects
  // throughout the session lifetime (pre-trace programs included) and writes them all
  // when the trace finishes.  sqtt_capture_code_objects_ is checked only at flush time.
  if (elf_binary == nullptr || elf_binary_size == 0 || kernel_name == nullptr) return;

  // Find the ELF symbol offset for this kernel to compute the code segment base address.
  const uint64_t sym_value = FindElfSymbolValue(elf_binary, elf_binary_size, kernel_name);
  const uint64_t base_address = (sym_value <= kernel_gpu_va) ? (kernel_gpu_va - sym_value) : 0;

  fprintf(stderr, "[CLR-Uber] AddKernelLoadEvent: kernel=%s gpu_va=0x%llx sym_value=0x%llx"
          " base_addr=0x%llx api_hash=0x%llx\n",
          kernel_name ? kernel_name : "(null)",
          static_cast<unsigned long long>(kernel_gpu_va),
          static_cast<unsigned long long>(sym_value),
          static_cast<unsigned long long>(base_address),
          static_cast<unsigned long long>(api_hash));

  // Accumulate — all entries are flushed as a single COLoadEvent chunk in
  // FlushKernelLoadEvents() because RGP only reads one COLoadEvent chunk per file.
  std::lock_guard<std::mutex> traceLock(trace_mutex_);
  const uint32_t pci_id = RgpFile::MakeDevDriverPciId(device_->info());
  pending_load_events_.push_back({pci_id, 0u, base_address, api_hash, 0u,
                                  GetSystemTimestamp()});
}

// ================================================================================================
// Writes all buffered ELF data (CodeObject + PsoCorrelation) and accumulated COLoadEvent
// entries as a single set of RDF chunks.  Called from CollectSqttResults() before EndTrace().
//
// Programs are loaded before the trace starts, so all three chunk types are deferred here
// rather than written at program-load time.  RGP needs all three to resolve kernel names:
//   CodeObject   → contains the device ELF; RGP parses its .symtab for symbol offsets
//   PsoCorrelation → links apiPsoHash (from PipelineBind marker) to code_object_hash
//   COLoadEvent  → maps (base_address + sym_offset) == kernelCodeHandle_ for address lookup
void RocUberTraceCaptureMgr::FlushPendingTraceData() {
  if (roc_trace_session_ == nullptr || !sqtt_capture_code_objects_) {
    pending_elfs_.clear();
    pending_load_events_.clear();
    return;
  }

  // ── CodeObject + PsoCorrelation chunks (one per unique ELF) ─────────────────────────────
  struct CodeObjectHeader {
    uint32_t pciId;
    uint64_t hashLower;  // Rgp128bitHash::low  = original_hash
    uint64_t hashUpper;  // Rgp128bitHash::high = 0 (FNV1a is 64-bit)
  };
  struct PsoCorrelationHeader { uint32_t count; };
  struct PsoCorrelation {
    uint32_t pciId;
    uint64_t apiPsoHash;
    uint64_t internalHashStable;  // Rgp128bitHash::low  — must match COLoadEvent hashLower
    uint64_t internalHashUnique;  // Rgp128bitHash::high — must match COLoadEvent hashUpper (0)
    char     apiLevelObjectName[64];
  };
  static const char kCodeObjChunkId[kRdfIdentifierSize]  = "CodeObject";
  static const char kPsoCorrelChunkId[kRdfIdentifierSize] = "PsoCorrelation";

  fprintf(stderr, "[CLR-Uber] FlushPendingTraceData: %zu ELFs, %zu COLoadEvents\n",
          pending_elfs_.size(), pending_load_events_.size());

  // ── CodeObject chunks (one per unique ELF) ───────────────────────────────────────────────
  // PAL writes one CodeObject chunk per code object; RGP builds a database with one entry
  // per chunk.  Write these first so the database is populated before the correlation chunks.
  for (const PendingElfData& elf_entry : pending_elfs_) {
    const CodeObjectHeader co_hdr = { elf_entry.pci_id, elf_entry.original_hash, 0u };
    roc_trace_session_->WriteDataChunk(kCodeObjChunkId, /*version=*/2,
                                       &co_hdr, sizeof(co_hdr),
                                       elf_entry.elf.data(), elf_entry.elf.size());
  }

  // ── PsoCorrelation chunk (single chunk with ALL records) ─────────────────────────────────
  // PAL writes one PsoCorrelation chunk containing all records (count=N).
  // RGP reads only the first PsoCorrelation chunk and expects count == number of CodeObject
  // database entries.  Writing one chunk per ELF (count=1 each) causes a count mismatch and
  // a crash when RGP tries to index into the correlation array by code-object index.
  if (!pending_elfs_.empty()) {
    std::vector<PsoCorrelation> pso_records;
    pso_records.reserve(pending_elfs_.size());
    for (const PendingElfData& elf_entry : pending_elfs_) {
      PsoCorrelation pc = {};
      pc.pciId              = elf_entry.pci_id;
      pc.apiPsoHash         = elf_entry.original_hash;
      pc.internalHashStable = elf_entry.original_hash;
      pc.internalHashUnique = 0;
      pso_records.push_back(pc);
    }
    const PsoCorrelationHeader pc_hdr = {
        static_cast<uint32_t>(pso_records.size()) };
    roc_trace_session_->WriteDataChunk(kPsoCorrelChunkId, /*version=*/3,
                                       &pc_hdr, sizeof(pc_hdr),
                                       pso_records.data(),
                                       pso_records.size() * sizeof(PsoCorrelation));
  }

  pending_elfs_.clear();

  // ── COLoadEvent chunk (single chunk with all kernel entries) ─────────────────────────────
  // RGP reads only the first COLoadEvent chunk, so all entries must be in one chunk.
  if (!pending_load_events_.empty()) {
    struct CodeObjectLoadEventHeader { uint32_t count; };
    static const char kLoaderEventChunkId[kRdfIdentifierSize] = "COLoadEvent";
    const CodeObjectLoadEventHeader le_hdr = {
        static_cast<uint32_t>(pending_load_events_.size()) };
    roc_trace_session_->WriteDataChunk(kLoaderEventChunkId, /*version=*/3,
                                       &le_hdr, sizeof(le_hdr),
                                       pending_load_events_.data(),
                                       pending_load_events_.size() * sizeof(KernelLoadEntry));
    pending_load_events_.clear();
  }
}

// ================================================================================================
// Injects SQTT thread-trace marker data into the HSA compute queue.
//
// PAL writes SQTT markers by issuing SET_UCONFIG_REG packets to SQ_THREAD_TRACE_USERDATA_2/3
// (mmSQ_THREAD_TRACE_USERDATA_2 = 0xC342, USERDATA_3 = 0xC343).  The SQTT hardware
// intercepts these register writes and records each dword as a ThreadTraceMarker token in
// the SQTT stream.  IT_NOP does NOT generate ThreadTraceMarker tokens — it is silently
// discarded by the SQTT HW.
//
// Marker dwords are written in pairs via IT_SET_UCONFIG_REG packets (opcode 0x79):
//   [PM4_HDR(0x79, body=N)] [reg_offset] [data[0]] [data[1]] ...
// where reg_offset = mmSQ_THREAD_TRACE_USERDATA_2 - UCONFIG_SPACE_START = 0xC342 - 0xC000 = 0x342.
// Each pair writes USERDATA_2 then USERDATA_3 consecutively.  An odd trailing dword uses
// a 3-dword packet (body=1) targeting USERDATA_2 alone.
//
// The MEC firmware requires an IT_INDIRECT_BUFFER jump into GPU-accessible memory for
// vendor AQL packets; inline PM4 in pm4_command[] is rejected (EC_QUEUE_PACKET_VENDOR_UNSUPPORTED).
// So the SET_UCONFIG_REG body lives in marker_cmd_buf_ (fine-grained host memory) and
// is reached via an IT_INDIRECT_BUFFER in the AQL packet's pm4_command[] field.
//
// Markers of any length are accepted.  One longer than kMarkerPayloadDwordsPerSlot is split
// across consecutive ring slots, the same way PAL's CmdInsertRgpTraceMarker re-allocates
// command-stream space mid-marker for unbounded packets.
void RocUberTraceCaptureMgr::WriteMarker(const VirtualGPU* gpu, const void* data,
                                         size_t data_size) const {
  assert((data_size % sizeof(uint32_t)) == 0);
  if (gpu == nullptr || data == nullptr || data_size == 0 || marker_cmd_buf_ == nullptr) {
    return;
  }

  // Build SET_UCONFIG_REG packets.  Mirrors PAL's CmdInsertRgpTraceMarker: raw struct bytes,
  // pairs to USERDATA_2+3, no GRBM write.
  const uint32_t* src       = static_cast<const uint32_t*>(data);
  uint32_t        remaining = static_cast<uint32_t>(data_size / sizeof(uint32_t));

  while (remaining > 0) {
    const uint32_t chunk_dwords =
        std::min(remaining, static_cast<uint32_t>(kMarkerPayloadDwordsPerSlot));
    uint32_t  cmd[kMaxMarkerPm4Dwords];
    uint32_t* out = cmd;

    for (uint32_t i = 0; i < chunk_dwords; ) {
      const uint32_t pair = std::min(chunk_dwords - i, 2u);
      *out++ = Pm4Header(kPacket3SetUconfigReg, /*body_dwords=*/1 + pair);
      *out++ = kUserdataReg2Offset;
      *out++ = src[i];
      if (pair == 2) *out++ = src[i + 1];
      i += pair;
    }

    SubmitPm4(gpu, cmd, static_cast<uint32_t>(out - cmd));
    src       += chunk_dwords;
    remaining -= chunk_dwords;
  }
}

// ================================================================================================
// Copies a PM4 command stream into the next marker ring slot and executes it on the HSA
// compute queue.  Split out of WriteMarker() so non-marker packets (see
// WriteThreadTraceMarkerEvent) reach the GPU the same proven way: the MEC firmware rejects
// inline PM4 in pm4_command[] with EC_QUEUE_PACKET_VENDOR_UNSUPPORTED, so the body must live
// in GPU-accessible memory reached by an IT_INDIRECT_BUFFER jump.
void RocUberTraceCaptureMgr::SubmitPm4(const VirtualGPU* gpu, const uint32_t* cmd_dwords,
                                       uint32_t num_dwords) const {
  assert(num_dwords > 0 && num_dwords * sizeof(uint32_t) <= kMarkerSlotBytes);
  if (gpu == nullptr || cmd_dwords == nullptr || num_dwords == 0 ||
      marker_cmd_buf_ == nullptr) {
    return;
  }

  // Pick the next slot in the marker IB ring buffer.
  const uint32_t slot_idx = marker_buf_idx_.fetch_add(1, std::memory_order_relaxed)
                            % kMarkerRingSize;
  auto* cmd = reinterpret_cast<uint32_t*>(
      reinterpret_cast<uintptr_t>(marker_cmd_buf_) + slot_idx * kMarkerSlotBytes);
  std::memcpy(cmd, cmd_dwords, num_dwords * sizeof(uint32_t));

  // Build the amd_aql_pm4_ib vendor-specific AQL packet:
  //   pm4_command[0]   = ven_hdr = AMD_AQL_FORMAT_PM4_IB (0x1)
  //   pm4_command[1..8] = IT_INDIRECT_BUFFER (4-dword PM4 packet)
  //   pm4_command[9..]  = reserved (zeroed)
  constexpr uint16_t kAmdAqlFormatPm4Ib = 0x1;
  const uintptr_t buf_addr = reinterpret_cast<uintptr_t>(cmd);

  // IT_INDIRECT_BUFFER header: type=3, opcode=0x3F, count=2 (4-dword packet, count=pkt_size-2)
  const uint32_t ib_hdr = Pm4Header(kPacket3Indirect, /*body_dwords=*/3);
  // DW1: IB_BASE_LO — bits[31:2] of byte address (hardware shifts left 2).
  const uint32_t ib_lo  = static_cast<uint32_t>(buf_addr & 0xFFFFFFFFu) & ~3u;
  // DW2: IB_BASE_HI — upper 16 bits of address.
  const uint32_t ib_hi  = static_cast<uint32_t>(buf_addr >> 32) & 0xFFFFu;
  // DW3: IB_SIZE[19:0] | IB_VALID[23].  Matches HSA runtime ExecutePM4 exactly.
  const uint32_t ib_ctrl = (num_dwords & 0xFFFFFu) | (1u << 23);

  hsa_ext_amd_aql_pm4_packet_t aql = {};
  auto* p = reinterpret_cast<uint16_t*>(aql.pm4_command);
  p[0] = kAmdAqlFormatPm4Ib;                       // ven_hdr
  auto* ib = reinterpret_cast<uint32_t*>(&p[1]);    // ib_jump_cmd[0..3]
  ib[0] = ib_hdr;
  ib[1] = ib_lo;
  ib[2] = ib_hi;
  ib[3] = ib_ctrl;
  constexpr uint32_t kAmdAqlPm4IbDwCountRemain = 0xA;
  ib[4] = kAmdAqlPm4IbDwCountRemain;                // dw_cnt_remain: remaining DWORDs in AQL slot after ib_jump_cmd

  VirtualGPU* mutable_gpu = const_cast<VirtualGPU*>(gpu);
  mutable_gpu->dispatchCounterAqlPacket(&aql, PerfCounter::ROC_GFX9,
                                        /*blocking=*/true, nullptr);
}

// ================================================================================================
// Emits the per-dispatch SQTT event separator: an EVENT_WRITE of THREAD_TRACE_MARKER.
//
// The marker is therefore a separator placed AFTER a dispatch's waves, not before it: waves of
// dispatch 0 see counter 0, this packet bumps it to 1, waves of dispatch 1 see 1, and so on.
void RocUberTraceCaptureMgr::WriteThreadTraceMarkerEvent(const VirtualGPU* gpu) const {
  // PM4_ME_NON_SAMPLE_EVENT_WRITE
  const uint32_t cmd[2] = {Pm4Header(kPacket3EventWrite, /*body_dwords=*/1),
                           kVgtEventThreadTraceMarker};
  SubmitPm4(gpu, cmd, 2);
}

// ================================================================================================
// WriteCbStartMarker / WriteCbEndMarker — wrap each dispatch group with command-buffer
// start/end markers so RGP's instrumentation processor can track command-buffer boundaries.
//
// device_id (64-bit) must be identical in CbStart and CbEnd.  We derive it from the HSA
// agent handle — a stable, unique-per-device value for the lifetime of the process.
// cbID uses the low 20 bits of the queue doorbell handle, matching WriteComputeBindMarker().
// queueIndex=0 and queueFlags=0: single compute queue, no semaphore-timing capability.
void RocUberTraceCaptureMgr::WriteCbStartMarker(const VirtualGPU* gpu) const {
  RgpSqttMarkerCbStart marker = {};
  marker.identifier = RgpSqttMarkerIdentifierCbStart;
  marker.extDwords  = 0;
  marker.cbID       = current_cmd_buf_id_;
  marker.queueIndex = 0;

  // Derive a stable 64-bit device_id from the HSA agent handle.
  const uint64_t agent_handle = device_->getBackendDevice().handle;
  marker.deviceIdLow  = static_cast<uint32_t>(agent_handle & 0xFFFFFFFFu);
  marker.deviceIdHigh = static_cast<uint32_t>(agent_handle >> 32);
  marker.queueFlags   = 0;  // compute queue — no SQTT semaphore timing

  WriteMarker(gpu, &marker, sizeof(marker));
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteCbEndMarker(const VirtualGPU* gpu) const {
  RgpSqttMarkerCbEnd marker = {};
  marker.identifier = RgpSqttMarkerIdentifierCbEnd;
  marker.extDwords  = 0;
  marker.cbID       = current_cmd_buf_id_;

  const uint64_t agent_handle = device_->getBackendDevice().handle;
  marker.deviceIdLow  = static_cast<uint32_t>(agent_handle & 0xFFFFFFFFu);
  marker.deviceIdHigh = static_cast<uint32_t>(agent_handle >> 32);

  WriteMarker(gpu, &marker, sizeof(marker));
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteComputeBindMarker(const VirtualGPU* gpu,
                                                    uint64_t api_hash) const {
  RgpSqttMarkerPipelineBind marker = {};
  marker.identifier = RgpSqttMarkerIdentifierBindPipeline;
  marker.extDwords  = 0;
  marker.bindPoint = 1;  // Compute bind point

  // Per-dispatch command-buffer ID, the analogue of PAL's gpu->queue(MainEngine).cmdBufId().
  // Claimed in PreDispatch so every marker of this dispatch agrees.
  marker.cbID = current_cmd_buf_id_;

  memcpy(marker.apiPsoHash, &api_hash, sizeof(api_hash));

  WriteMarker(gpu, &marker, sizeof(marker));
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteEventWithDimsMarker(const VirtualGPU* gpu,
                                                      RgpSqttMarkerEventType api_type,
                                                      uint32_t x, uint32_t y,
                                                      uint32_t z) const {
  assert(api_type != RgpSqttMarkerEventType::Invalid);

  RgpSqttMarkerEventWithDims eventWithDims = {};
  eventWithDims.event.identifier  = RgpSqttMarkerIdentifierEvent;
  eventWithDims.event.extDwords   = 0;  // threadX/Y/Z handled via has_thread_dimensions bit
  eventWithDims.event.apiType     = static_cast<uint32_t>(api_type);
  eventWithDims.event.hasThreadDims = 1;
  eventWithDims.event.cmdID       = current_event_id_++;
  eventWithDims.threadX = x;
  eventWithDims.threadY = y;
  eventWithDims.threadZ = z;

  // Same per-dispatch cbID as WriteComputeBindMarker().
  eventWithDims.event.cbID = current_cmd_buf_id_;

  WriteMarker(gpu, &eventWithDims, sizeof(eventWithDims));
}

// ================================================================================================
void RocUberTraceCaptureMgr::WriteUserEventMarker(const VirtualGPU* gpu,
                                                  RgpSqttMarkerUserEventType event_type,
                                                  const std::string& name) const {
  memset(user_event_, 0, sizeof(RgpSqttMarkerUserEventWithString));

  user_event_->header.identifier = RgpSqttMarkerIdentifierUserEvent;
  user_event_->header.dataType = event_type;

  size_t markerSize = sizeof(user_event_->header);

  if (event_type != RgpSqttMarkerUserEventPop) {
    size_t strLength =
        std::min(name.size(), RgpSqttMaxUserEventStringLengthInDwords * sizeof(uint32_t));
    for (size_t i = 0; i < strLength; ++i) {
      uint32_t c = static_cast<uint32_t>(static_cast<unsigned char>(name[i]));
      user_event_->stringData[i / 4] |= (c << (8 * (i % 4)));
    }
    user_event_->stringLength = static_cast<uint32_t>(strLength);
    const size_t strDwords = (strLength + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    markerSize += sizeof(uint32_t);         // stringLength field
    markerSize += sizeof(uint32_t) * strDwords;
  }

  WriteMarker(gpu, user_event_, markerSize);
}

}  // namespace amd::roc

#endif  // ROC_GPUOPEN
