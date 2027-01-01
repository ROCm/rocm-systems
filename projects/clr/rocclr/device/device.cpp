/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "device/device.hpp"
#include "thread/monitor.hpp"
#include "utils/options.hpp"
#include "comgrctx.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>

#if defined(WITH_HSA_DEVICE)
#include "device/rocm/rocdevice.hpp"
extern amd::AppProfile* rocCreateAppProfile();
#endif

#if defined(WITH_PAL_DEVICE)
// namespace amd::pal {
extern bool PalDeviceLoad();
extern void PalDeviceUnload();
//}
#endif  // WITH_PAL_DEVICE

#include "platform/runtime.hpp"
#include "platform/program.hpp"
#include "thread/monitor.hpp"
#include "amdocl/cl_common.hpp"
#include "utils/options.hpp"
#include "utils/versions.hpp"  // AMD_PLATFORM_INFO

#if defined(HAVE_BLOWFISH_H)
#include "blowfish/oclcrypt.hpp"
#endif

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <link.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#endif
#include <vector>
#include <string>
#include <cstring>
#include <cstdio>
#include <sstream>
#include <fstream>
#include <set>
#include <algorithm>
#include <numeric>

namespace {

constexpr char hsaIsaNamePrefix[] = "amdgcn-amd-amdhsa--";

}  // namespace

namespace amd::device {
extern const char* BlitLinearSourceCode;
extern const char* BlitImageSourceCode;

bool VirtualDevice::ActiveWait() const { return device_().ActiveWait(); }

}  // namespace amd::device

static_assert(static_cast<uint32_t>(device::Memory::MemAccess::kMemAccessNone) ==
                  static_cast<uint32_t>(amd::Device::VmmAccess::kNone),
              "Mem Access Flag None mismatch between Device and Memory!");
static_assert(static_cast<uint32_t>(device::Memory::MemAccess::kMemAccessRead) ==
                  static_cast<uint32_t>(amd::Device::VmmAccess::kReadOnly),
              "Mem Access Flag Read mismatch between Device and Memory!");
static_assert(static_cast<uint32_t>(device::Memory::MemAccess::kMemAccessReadWrite) ==
                  static_cast<uint32_t>(amd::Device::VmmAccess::kReadWrite),
              "Mem Access Flag Read Write mismatch between Device and Memory!");

namespace amd {

std::recursive_mutex Device::lockP2P_;
std::pair<const Isa*, const Isa*> Isa::supportedIsas() {
  constexpr amd::Isa::Feature NONE = amd::Isa::Feature::Unsupported;
  constexpr amd::Isa::Feature ANY = amd::Isa::Feature::Any;
  constexpr amd::Isa::Feature OFF = amd::Isa::Feature::Disabled;
  constexpr amd::Isa::Feature ON = amd::Isa::Feature::Enabled;

  static constexpr Isa supportedIsas_[] = {

      // NOTE: Add new targets by adding rows for each permutation of the SRAMECC
      // and XNACK target feature values. If the target does not support the
      // feature then only NONE is used. If it supports the feature than include
      // rows for ANY, OFF and ON (but not NONE).
      //
      // Use the Target ID syntax. This comprises the processor name, followed by
      // the target feature settings in alphebetic order separated by ':'. If a
      // target feature is omitted it means either it is not supported, or it has
      // the ANY value. If the target feature is disabled then use a '-' suffix,
      // and if enabled use a '+' suffix.
      //
      // If the AMD IL compilers do not support the target, then use
      // nullptr for the ID.
      //
      // -- Compiler --|-- Runtime --|-- IP --|-- Target --|-- Target Properties --
      //               |  Supported  | Version|  Features  |
      // --------------|-------------|--------|------------|-----------------------
      //   Target ID   |   ROC PAL   | Major  |  SRAMECC   | SIMD/CU
      //               |             |  Minor |   XNACK    |  SIMD Width
      //               |             |   Step |            |   Instr Width
      //               |             |        |            |    Bank Width
      //               |             |        |            |     LDS Size
      //               |             |        |            |      Mem Banks
      //               |             |        |            |       LDS Alignment
      {"gfx801", true, true, 8, 0, 1, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx801:xnack-", true, false, 8, 0, 1, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx801:xnack+", true, true, 8, 0, 1, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx802", true, true, 8, 0, 2, NONE, NONE, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx803", true, true, 8, 0, 3, NONE, NONE, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx805", true, true, 8, 0, 5, NONE, NONE, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx810", true, true, 8, 1, 0, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx810:xnack-", true, false, 8, 1, 0, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx810:xnack+", true, true, 8, 1, 0, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx900", true, true, 9, 0, 0, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx900:xnack-", true, true, 9, 0, 0, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx900:xnack+", true, true, 9, 0, 0, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx902", true, true, 9, 0, 2, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx902:xnack-", true, true, 9, 0, 2, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx902:xnack+", true, true, 9, 0, 2, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx904", true, true, 9, 0, 4, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx904:xnack-", true, true, 9, 0, 4, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx904:xnack+", true, true, 9, 0, 4, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906", true, true, 9, 0, 6, ANY, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:sramecc-", true, true, 9, 0, 6, OFF, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:sramecc+", true, true, 9, 0, 6, ON, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:xnack-", true, true, 9, 0, 6, ANY, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:xnack+", true, true, 9, 0, 6, ANY, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:sramecc-:xnack-", true, true, 9, 0, 6, OFF, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx906:sramecc-:xnack+", true, true, 9, 0, 6, OFF, ON, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx906:sramecc+:xnack-", true, true, 9, 0, 6, ON, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx906:sramecc+:xnack+", true, true, 9, 0, 6, ON, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908", true, false, 9, 0, 8, ANY, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908:sramecc-", true, false, 9, 0, 8, OFF, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908:sramecc+", true, false, 9, 0, 8, ON, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908:xnack-", true, false, 9, 0, 8, ANY, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908:xnack+", true, false, 9, 0, 8, ANY, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx908:sramecc-:xnack-", true, false, 9, 0, 8, OFF, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx908:sramecc-:xnack+", true, false, 9, 0, 8, OFF, ON, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx908:sramecc+:xnack-", true, false, 9, 0, 8, ON, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx908:sramecc+:xnack+", true, false, 9, 0, 8, ON, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx909", false, true, 9, 0, 2, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx909:xnack-", false, true, 9, 0, 2, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx909:xnack+", false, true, 9, 0, 2, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a", true, false, 9, 0, 10, ANY, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a:sramecc-", true, false, 9, 0, 10, OFF, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a:sramecc+", true, false, 9, 0, 10, ON, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a:xnack-", true, false, 9, 0, 10, ANY, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a:xnack+", true, false, 9, 0, 10, ANY, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90a:sramecc-:xnack-", true, false, 9, 0, 10, OFF, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx90a:sramecc-:xnack+", true, false, 9, 0, 10, OFF, ON, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx90a:sramecc+:xnack-", true, false, 9, 0, 10, ON, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx90a:sramecc+:xnack+", true, false, 9, 0, 10, ON, ON, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx942", true, false, 9, 4, 2, ANY, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx942:sramecc-", true, false, 9, 4, 2, OFF, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx942:sramecc+", true, false, 9, 4, 2, ON, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx942:xnack-", true, false, 9, 4, 2, ANY, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx942:xnack+", true, false, 9, 4, 2, ANY, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx942:sramecc-:xnack-", true, false, 9, 4, 2, OFF, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx942:sramecc-:xnack+", true, false, 9, 4, 2, OFF, ON, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx942:sramecc+:xnack-", true, false, 9, 4, 2, ON, OFF, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx942:sramecc+:xnack+", true, false, 9, 4, 2, ON, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90c", true, true, 9, 0, 12, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90c:xnack-", true, true, 9, 0, 12, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx90c:xnack+", true, true, 9, 0, 12, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx950", true, false, 9, 5, 0, ANY, ANY, 4, 16, 1, 256, 160 * Ki, 64, 1280},
      {"gfx950:sramecc-", true, false, 9, 5, 0, OFF, ANY, 4, 16, 1, 256, 160 * Ki, 64, 1280},
      {"gfx950:sramecc+", true, false, 9, 5, 0, ON, ANY, 4, 16, 1, 256, 160 * Ki, 64, 1280},
      {"gfx950:xnack-", true, false, 9, 5, 0, ANY, OFF, 4, 16, 1, 256, 160 * Ki, 64, 1280},
      {"gfx950:xnack+", true, false, 9, 5, 0, ANY, ON, 4, 16, 1, 256, 160 * Ki, 64, 1280},
      {"gfx950:sramecc-:xnack-", true, false, 9, 5, 0, OFF, OFF, 4, 16, 1, 256, 160 * Ki,
       64, 1280},
      {"gfx950:sramecc-:xnack+", true, false, 9, 5, 0, OFF, ON, 4, 16, 1, 256, 160 * Ki,
       64, 1280},
      {"gfx950:sramecc+:xnack-", true, false, 9, 5, 0, ON, OFF, 4, 16, 1, 256, 160 * Ki,
       64, 1280},
      {"gfx950:sramecc+:xnack+", true, false, 9, 5, 0, ON, ON, 4, 16, 1, 256, 160 * Ki,
       64, 1280},
      {"gfx9-generic", true, true, 9, 0, 0, NONE, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-generic:xnack-", true, true, 9, 0, 0, NONE, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-generic:xnack+", true, true, 9, 0, 0, NONE, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-4-generic", true, true, 9, 4, 0, ANY, ANY, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-4-generic:sramecc-", true, true, 9, 4, 0, OFF, ANY, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx9-4-generic:sramecc+", true, true, 9, 4, 0, ON, ANY, 4, 16, 1, 256, 64 * Ki,
       32, 512},
      {"gfx9-4-generic:xnack-", true, true, 9, 4, 0, ANY, OFF, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-4-generic:xnack+", true, true, 9, 4, 0, ANY, ON, 4, 16, 1, 256, 64 * Ki, 32, 512},
      {"gfx9-4-generic:sramecc-:xnack-", true, true, 9, 4, 0, OFF, OFF, 4, 16, 1, 256,
       64 * Ki, 32, 512},
      {"gfx9-4-generic:sramecc-:xnack+", true, true, 9, 4, 0, OFF, ON, 4, 16, 1, 256,
       64 * Ki, 32, 512},
      {"gfx9-4-generic:sramecc+:xnack-", true, true, 9, 4, 0, ON, OFF, 4, 16, 1, 256,
       64 * Ki, 32, 512},
      {"gfx9-4-generic:sramecc+:xnack+", true, true, 9, 4, 0, ON, ON, 4, 16, 1, 256,
       64 * Ki, 32, 512},
      {"gfx1010", true, true, 10, 1, 0, NONE, ANY, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1010:xnack-", true, true, 10, 1, 0, NONE, OFF, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1010:xnack+", true, true, 10, 1, 0, NONE, ON, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1011", true, true, 10, 1, 1, NONE, ANY, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1011:xnack-", true, true, 10, 1, 1, NONE, OFF, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1011:xnack+", true, true, 10, 1, 1, NONE, ON, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1012", true, true, 10, 1, 2, NONE, ANY, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1012:xnack-", true, true, 10, 1, 2, NONE, OFF, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1012:xnack+", true, true, 10, 1, 2, NONE, ON, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1013", true, false, 10, 1, 3, NONE, ANY, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1013:xnack-", true, false, 10, 1, 3, NONE, OFF, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1013:xnack+", true, false, 10, 1, 3, NONE, ON, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx10-1-generic", true, true, 10, 1, 0, NONE, ANY, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx10-1-generic:xnack-", true, true, 10, 1, 0, NONE, OFF, 2, 32, 1, 256, 64 * Ki,
       32, 1024},
      {"gfx10-1-generic:xnack+", true, true, 10, 1, 0, NONE, ON, 2, 32, 1, 256, 64 * Ki,
       32, 1024},
      {"gfx1030", true, true, 10, 3, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1031", true, true, 10, 3, 1, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1032", true, true, 10, 3, 2, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1033", true, false, 10, 3, 3, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1034", true, true, 10, 3, 4, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1035", true, true, 10, 3, 5, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1036", true, true, 10, 3, 6, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx10-3-generic", true, true, 10, 3, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1100", true, true, 11, 0, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1101", true, true, 11, 0, 1, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1102", true, true, 11, 0, 2, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1103", true, true, 11, 0, 3, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1150", true, true, 11, 5, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1151", true, true, 11, 5, 1, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1152", true, true, 11, 5, 2, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1153", true, true, 11, 5, 3, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1170", true, true, 11, 7, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1171", true, true, 11, 7, 1, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx11-generic", true, true, 11, 0, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx11-7-generic", true, true, 11, 7, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1200", true, true, 12, 0, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1201", true, true, 12, 0, 1, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx1250", true, true, 12, 5, 0, NONE, NONE, 4, 32, 1, 256, 320* Ki, 64, 1024},
      {"gfx1250-strict", true, true, 12, 5, 0, NONE, NONE, 4, 32, 1, 256, 320* Ki, 64, 1024},
      {"gfx1251", true, true, 12, 5, 1, NONE, NONE, 4, 32, 1, 256, 320* Ki, 64, 1024},
      {"gfx12-generic", true, true, 12, 0, 0, NONE, NONE, 2, 32, 1, 256, 64 * Ki, 32, 1024},
      {"gfx12-5-generic", true, true, 12, 5, 0, NONE, NONE, 4, 32, 1, 256, 320* Ki, 64, 1024},
  };
  return std::make_pair(std::begin(supportedIsas_), std::end(supportedIsas_));
}

std::string Isa::processorName() const {
  std::string processor(targetId_);
  return processor.substr(0, processor.find(':'));
}

std::string Isa::isaName() const { return std::string(hsaIsaNamePrefix) + targetId(); }

bool Isa::isCompatible(const Isa& codeObjectIsa, const Isa& agentIsa) {
  bool isGeneric = std::strstr(codeObjectIsa.targetId(), "generic") != nullptr;
  if (isGeneric) {
    if (codeObjectIsa.versionMajor() != agentIsa.versionMajor() ||
        codeObjectIsa.versionMinor() > agentIsa.versionMinor() ||
        (codeObjectIsa.versionMinor() == agentIsa.versionMinor() &&
         codeObjectIsa.versionStepping() > agentIsa.versionStepping())) {
      return false;
    }
#ifdef DEBUG
    // Only check in DEBUG mode
    if (std::strstr(agentIsa.targetId(), "gfx906") != nullptr) {
      // For the generic target of gfx906, codeObjectIsa.isSrameccSupported() == false while
      // agentIsa.isSrameccSupported() = true
      assert(agentIsa.sramecc() != Feature::Any);
    } else {
      assert(codeObjectIsa.isSrameccSupported() == agentIsa.isSrameccSupported() &&
             agentIsa.sramecc() != Feature::Any);
    }
#endif
  } else {
    if (codeObjectIsa.versionMajor() != agentIsa.versionMajor() ||
        codeObjectIsa.versionMinor() != agentIsa.versionMinor() ||
        codeObjectIsa.versionStepping() != agentIsa.versionStepping())
      return false;
    assert(codeObjectIsa.isSrameccSupported() == agentIsa.isSrameccSupported() &&
           agentIsa.sramecc() != Feature::Any);
  }
  if ((codeObjectIsa.sramecc() == Feature::Enabled ||
       codeObjectIsa.sramecc() == Feature::Disabled) &&
      codeObjectIsa.sramecc() != agentIsa.sramecc())
    return false;

  assert(codeObjectIsa.isXnackSupported() == agentIsa.isXnackSupported() &&
         agentIsa.xnack() != Feature::Any);
  if ((codeObjectIsa.xnack() == Feature::Enabled || codeObjectIsa.xnack() == Feature::Disabled) &&
      codeObjectIsa.xnack() != agentIsa.xnack())
    return false;

  return true;
}

const Isa* Isa::findIsa(const char* isaName) {
  if (!isaName) return nullptr;
  const char* prefix = std::strstr(isaName, hsaIsaNamePrefix);
  if (prefix != isaName) return nullptr;
  const char* targetId = isaName + std::strlen(hsaIsaNamePrefix);
  auto supportedIsas_ = supportedIsas();
  auto isaIter = std::find_if(supportedIsas_.first, supportedIsas_.second, [&](const Isa& isa) {
    return std::strcmp(targetId, isa.targetId_) == 0;
  });
  return isaIter == supportedIsas_.second ? nullptr : isaIter;
}

const Isa* Isa::findIsa(uint32_t versionMajor, uint32_t versionMinor, uint32_t versionStepping,
                        Isa::Feature sramecc, Isa::Feature xnack) {
  auto supportedIsas_ = supportedIsas();
  auto isaIter = std::find_if(supportedIsas_.first, supportedIsas_.second, [&](const Isa& isa) {
    return versionMajor == isa.versionMajor_ && versionMinor == isa.versionMinor_ &&
           versionStepping == isa.versionStepping_ &&
           (isa.sramecc_ == amd::Isa::Feature::Unsupported || isa.sramecc_ == sramecc) &&
           (isa.xnack_ == amd::Isa::Feature::Unsupported || isa.xnack_ == xnack);
  });
  return isaIter == supportedIsas_.second ? nullptr : isaIter;
}

const Isa* Isa::begin() { return supportedIsas().first; }

const Isa* Isa::end() { return supportedIsas().second; }

std::vector<Device*>* Device::devices_ = nullptr;
AppProfile Device::appProfile_;

Context* Device::glb_ctx_ = nullptr;
// P2P Staging Lock
std::recursive_mutex Device::p2p_stage_ops_;
Memory* Device::p2p_stage_ = nullptr;

std::atomic<cl_int> Device::gpu_error_{CL_SUCCESS};

std::shared_mutex MemObjMap::AllocatedLock_ ROCCLR_INIT_PRIORITY(101);
std::map<uintptr_t, amd::Memory*> MemObjMap::MemObjMap_ ROCCLR_INIT_PRIORITY(101);
std::map<uintptr_t, amd::Memory*> MemObjMap::VirtualMemObjMap_ ROCCLR_INIT_PRIORITY(101);
std::map<MemObjMap::IpcMemHandle, amd::Memory*> MemObjMap::IpcHandleMemObjMap_ ROCCLR_INIT_PRIORITY(
    101);


void MemObjMap::AddMemObj(const void* k, amd::Memory* v) {
  std::unique_lock lock(AllocatedLock_);
  auto rval = MemObjMap_.insert({reinterpret_cast<uintptr_t>(k), v});
  if (!rval.second) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM, "Memobj map already has an entry for ptr: 0x%x",
                      reinterpret_cast<uintptr_t>(k));
  }
}

void MemObjMap::RemoveMemObj(const void* k) {
  std::unique_lock lock(AllocatedLock_);
  auto rval = MemObjMap_.erase(reinterpret_cast<uintptr_t>(k));
  guarantee(rval == 1, "Memobj map does not have ptr: 0x%x", reinterpret_cast<uintptr_t>(k));
}

MemObjMap::LookupResult MemObjMap::findMemObjNoLock(const void* ptr, Device* dev) {
  uintptr_t key = reinterpret_cast<uintptr_t>(ptr);

  // Global map: upper_bound - 1 is the only candidate. Entries can overlap or nest (for example
  // buffer views from hipExternalMemoryGetMappedBuffer), so a later key may take over part of an
  // entry's range. A hit returns the length over which this same entry stays the answer: the
  // allocation size, cut at the next key. That length is non-zero and marks the result cacheable.
  auto next = MemObjMap_.upper_bound(key);
  auto it = next;
  if (it != MemObjMap_.begin()) {
    --it;
    amd::Memory* mem = it->second;
    size_t mem_size = (mem->getMemFlags() & ROCCLR_MEM_PHYMEM)
                          ? sizeof(mem->getUserData().hsa_handle)
                          : mem->getSize();
    if (key >= it->first && key < (it->first + mem_size)) {
      size_t valid_size = mem_size;
      if (next != MemObjMap_.end()) {
        valid_size = std::min<size_t>(mem_size, next->first - it->first);
      }
      return {mem, key - it->first, valid_size};
    }
  }

  // Per-device VA maps on Windows have overlapping ranges, so their results are
  // not cacheable (size 0).
  if (IS_WINDOWS && dev != nullptr) {
    size_t offset = 0;
    amd::Memory* mem = dev->FindDevMemObj(ptr, &offset);
    return {mem, offset, 0};
  }

  return {nullptr, 0, 0};
}

amd::Memory* MemObjMap::FindMemObj(const void* k, size_t* offset, Device* dev) {
  std::shared_lock lock(AllocatedLock_);
  auto result = findMemObjNoLock(k, dev);
  if (offset != nullptr) {
    *offset = result.offset;
  }
  return result.memory;
}

amd::Memory* MemObjMap::FindOverlap(const void* ptr, size_t size) {
  if (size == 0) {
    return nullptr;
  }
  std::shared_lock lock(AllocatedLock_);

  uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t end = start + size;  // exclusive

  auto it = MemObjMap_.upper_bound(end - 1);
  if (it != MemObjMap_.begin()) {
    --it;
    amd::Memory* mem = it->second;
    size_t mem_size = (mem->getMemFlags() & ROCCLR_MEM_PHYMEM)
                          ? sizeof(mem->getUserData().hsa_handle)
                          : mem->getSize();
    if ((it->first + mem_size) > start) {
      return mem;
    }
  }
  return nullptr;
}

amd::Memory* MemObjMap::FindAndRemoveMemObj(const void* k) {
  std::unique_lock lock(AllocatedLock_);
  uintptr_t key = reinterpret_cast<uintptr_t>(k);

  // Find the memory object in the map using upper_bound
  auto it = MemObjMap_.upper_bound(key);
  if (it == MemObjMap_.begin()) {
    return nullptr;
  }
  --it;
  amd::Memory* mem = it->second;
  size_t mem_size = (mem->getMemFlags() & ROCCLR_MEM_PHYMEM)
                        ? sizeof(mem->getUserData().hsa_handle)
                        : mem->getSize();
  if (key < it->first || key >= (it->first + mem_size)) {
    return nullptr;
  }

  // Found - remove and return
  MemObjMap_.erase(it);
  return mem;
}

void MemObjMap::FindMemObjBatch(const void* const* ptrs, size_t count,
                                 std::vector<amd::Memory*>& memories,
                                 std::vector<size_t>& offsets, Device* dev) {
  if (memories.size() != count) {
    memories.resize(count);
  }
  if (offsets.size() != count) {
    offsets.resize(count);
  }

  std::shared_lock lock(AllocatedLock_);

  for (size_t i = 0; i < count; ++i) {
    auto result = findMemObjNoLock(ptrs[i], dev);
    memories[i] = result.memory;
    offsets[i] = result.offset;
  }
}

void MemObjMap::FindMemObjBatchPairs(const void* const* srcs, const void* const* dsts,
                                      size_t count,
                                      std::vector<amd::Memory*>& src_memories,
                                      std::vector<amd::Memory*>& dst_memories,
                                      std::vector<size_t>& src_offsets,
                                      std::vector<size_t>& dst_offsets, Device* dev,
                                      size_t* object_count) {
  if (src_memories.size() != count) {
    src_memories.resize(count);
  }
  if (dst_memories.size() != count) {
    dst_memories.resize(count);
  }
  if (src_offsets.size() != count) {
    src_offsets.resize(count);
  }
  if (dst_offsets.size() != count) {
    dst_offsets.resize(count);
  }

  std::shared_lock lock(AllocatedLock_);

  constexpr int kRangeCacheSize = 16;  // src + dst base pointers across up to 8 GPUs
  constexpr int kWarmupProbes = 64;
  constexpr int kMinHitPercent = 25;   // give up below this hit rate after warmup
  struct RangeEntry {
    uintptr_t base;
    uintptr_t end;
    amd::Memory* memory;
  };
  RangeEntry range_cache[kRangeCacheSize];
  int cache_count = 0;
  int cache_next = 0;
  int probes = 0;
  int hits = 0;
  bool cache_active = !DEBUG_CLR_DISABLE_MEMOBJ_CACHE;

  // `last` is the slot that resolved the previous pointer of the same side, -1 for none. Slots
  // are reused once the cache is full, so it is only a hint.
  auto resolve = [&](const void* ptr, int& last) -> LookupResult {
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    LookupResult result{nullptr, 0, 0};
    bool resolved = false;
    const auto inside = [&](int c) {
      return (key - range_cache[c].base) < (range_cache[c].end - range_cache[c].base);
    };

    if (cache_active) {
      ++probes;
      // Try the previous slot first. Otherwise test every cached range with no early exit: an
      // exit at the matching range is data dependent, and how well it is predicted varies with
      // the code layout. The ranges are disjoint, so at most one matches.
      int found = -1;
      if (last >= 0 && inside(last)) {
        found = last;
      } else {
        for (int c = 0; c < cache_count; ++c) {
          found = inside(c) ? c : found;
        }
      }
      if (found >= 0) {
        result = {range_cache[found].memory, key - range_cache[found].base, 0};
        ++hits;
        resolved = true;
        last = found;
      }
    }

    if (!resolved) {
      result = findMemObjNoLock(ptr, dev);
      // size != 0 marks a global-map hit; [base, base + size) is exactly the keys a fresh
      // lookup resolves to this entry (the range base is key - offset). Windows VA-map hits
      // report size 0.
      if (cache_active && result.size != 0) {
        const uintptr_t base = key - result.offset;
        range_cache[cache_next] = {base, base + result.size, result.memory};
        last = cache_next;
        cache_next = (cache_next + 1) % kRangeCacheSize;
        if (cache_count < kRangeCacheSize) {
          ++cache_count;
        }
      }
    }

    // Give up if the batch doesn't reuse allocations after the warmup.
    if (cache_active && probes >= kWarmupProbes && (hits * (100 / kMinHitPercent) < probes)) {
      cache_active = false;
    }
    return result;
  };

  size_t i = 0;
  int last_src = -1;
  int last_dst = -1;
  for (; i < count && cache_active; ++i) {
    auto src_result = resolve(srcs[i], last_src);
    src_memories[i] = src_result.memory;
    src_offsets[i] = src_result.offset;

    auto dst_result = resolve(dsts[i], last_dst);
    dst_memories[i] = dst_result.memory;
    dst_offsets[i] = dst_result.offset;
  }
  if (object_count != nullptr) {
    // Unknown (0) once the cache is full or gave up: the batch has at least that many objects.
    *object_count =
        (cache_active && cache_count < kRangeCacheSize) ? static_cast<size_t>(cache_count) : 0;
  }
  // Once the cache self-disables, finish on the plain path (no probe overhead).
  for (; i < count; ++i) {
    auto s = findMemObjNoLock(srcs[i], dev);
    src_memories[i] = s.memory;
    src_offsets[i] = s.offset;
    auto d = findMemObjNoLock(dsts[i], dev);
    dst_memories[i] = d.memory;
    dst_offsets[i] = d.offset;
  }
}

void MemObjMap::FindMemObjPairs(const void* src, const void* dst,
                                 amd::Memory*& src_memory, amd::Memory*& dst_memory,
                                 size_t& src_offset, size_t& dst_offset, Device* dev) {
  std::shared_lock lock(AllocatedLock_);

  auto src_result = findMemObjNoLock(src, dev);
  src_memory = src_result.memory;
  src_offset = src_result.offset;

  auto dst_result = findMemObjNoLock(dst, dev);
  dst_memory = dst_result.memory;
  dst_offset = dst_result.offset;
}

void MemObjMap::UpdateAccess(amd::Device* peerDev) {
  if (peerDev == nullptr) {
    return;
  }
  // Provides access to all memory allocated on peerDev but
  // hsa_amd_agents_allow_access was not called because there was no peer
  std::shared_lock lock(AllocatedLock_);
  for (auto it : MemObjMap_) {
    const std::vector<Device*>& devices = it.second->getContext().devices();
    if (devices.size() == 1 && devices[0] == peerDev) {
      device::Memory* devMem = it.second->getDeviceMemory(*devices[0]);
      if (!devMem->getAllowedPeerAccess()) {
        peerDev->deviceAllowAccess(reinterpret_cast<void*>(it.first));
        devMem->setAllowedPeerAccess(true);
      }
    }
  }
}

void MemObjMap::Purge(amd::Device* dev) {
  assert(dev != nullptr);
  std::vector<amd::Memory*> toRelease{};
  {
    std::unique_lock lock(AllocatedLock_);
    for (auto it = MemObjMap_.cbegin(); it != MemObjMap_.cend();) {
      amd::Memory* memObj = it->second;
      unsigned int flags = memObj->getMemFlags();
      const std::vector<Device*>& devices = memObj->getContext().devices();
      if (devices.size() == 1 && devices[0] == dev && !(flags & ROCCLR_MEM_INTERNAL_MEMORY)) {
        toRelease.push_back(memObj);
        it = MemObjMap_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Release memObjs outside the locked region
  // memObj->release() may trigger RemoveIpcHandleMemObj() call if memObj is an IpcBuffer
  // where the lock would be acquired a second time
  for (auto* memObj : toRelease) {
    memObj->release();
  }
}

void MemObjMap::AddVirtualMemObj(const void* k, amd::Memory* v) {
  std::unique_lock lock(AllocatedLock_);
  auto rval = VirtualMemObjMap_.insert({reinterpret_cast<uintptr_t>(k), v});
  if (!rval.second) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
            "Virtual Memobj map already has an entry for ptr: 0x%x",
            reinterpret_cast<uintptr_t>(k));
  }
}

void MemObjMap::RemoveVirtualMemObj(const void* k) {
  std::unique_lock lock(AllocatedLock_);
  auto rval = VirtualMemObjMap_.erase(reinterpret_cast<uintptr_t>(k));
  guarantee(rval == 1, "Virtual Memobj map does not have ptr: 0x%x",
            reinterpret_cast<uintptr_t>(k));
}

amd::Memory* MemObjMap::FindVirtualMemObj(const void* k) {
  std::shared_lock lock(AllocatedLock_);
  uintptr_t key = reinterpret_cast<uintptr_t>(k);
  auto it = VirtualMemObjMap_.upper_bound(key);
  if (it == VirtualMemObjMap_.begin()) {
    return nullptr;
  }

  --it;
  amd::Memory* mem = it->second;
  if (key >= it->first && key < (it->first + mem->getSize())) {
    // the k is in the range
    return mem;
  } else {
    return nullptr;
  }
}

void MemObjMap::AddIpcHandleMemObj(const IpcMemHandle& k, amd::Memory* v) {
  std::unique_lock lock(AllocatedLock_);
  auto rval = IpcHandleMemObjMap_.insert({k, v});
  if (!rval.second) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
        "Error adding entry for Memobj 0x%x in IpcHandle map. The handle already exists.", v);
  }
}

void MemObjMap::RemoveIpcHandleMemObj(amd::Memory* v) {
  std::unique_lock lock(AllocatedLock_);

  for (const auto& it : IpcHandleMemObjMap_) {
    if (it.second == v) {
      IpcHandleMemObjMap_.erase(it.first);
      break;
    }
  }
}

amd::Memory* MemObjMap::FindIpcHandleMemObj(const IpcMemHandle& k) {
  std::shared_lock lock(AllocatedLock_);

  auto it = IpcHandleMemObjMap_.find(k);
  if (it == IpcHandleMemObjMap_.cend()) {
    return nullptr;
  }

  return it->second;
}

//==================================================================================================
bool Device::ValidateVirtualAddressRange(amd::Memory* vaddr_base_obj, amd::Memory* vaddr_sub_obj) {
  // Check if the start of the subbuffer is >= to base start.
  if (vaddr_base_obj->getSvmPtr() > vaddr_sub_obj->getSvmPtr()) {
    LogError("Sub buffer cannot start with addr lesser than base_start.");
    return false;
  }

  // Check if the new size belongs to the vaddr_base_obj range.
  address vaddr_base_end =
      reinterpret_cast<address>(vaddr_base_obj->getSvmPtr()) + vaddr_base_obj->getSize();
  address vaddr_sub_end =
      reinterpret_cast<address>(vaddr_sub_obj->getSvmPtr()) + vaddr_sub_obj->getSize();

  if (vaddr_sub_end > vaddr_base_end) {
    LogError("Sub buffer memory end cannot be greater than base_end. Return nullptr");
    return false;
  }

  return true;
}

//==================================================================================================
amd::Memory* Device::CreateVirtualBuffer(amd::Context& device_context, void* vptr, size_t size,
                                         int deviceId, int locationType, bool parent, bool kForceAlloc) {
  amd::Memory* vaddr_base_obj = nullptr;
  amd::Memory* vaddr_sub_obj = nullptr;
  constexpr bool kSysMemAlloc = false;
  constexpr bool kSkipAlloc = false;

  if (parent) {
    vaddr_base_obj = new (GlbCtx()) amd::Buffer(GlbCtx(), CL_MEM_VA_RANGE_AMD, size, vptr);
    if (vaddr_base_obj == nullptr) {
      LogError("failed to new a va range curr_mem_obj object!");
      return nullptr;
    }
    // This curr_mem_obj->create() does not create an actual memory but stores the memory info
    // with given vptr on ROCr backend.
    if (!vaddr_base_obj->create(nullptr, kSysMemAlloc, kSkipAlloc, kForceAlloc)) {
      LogError("failed to create a va range mem object");
      vaddr_base_obj->release();
      return nullptr;
    }

    amd::MemObjMap::AddVirtualMemObj(vaddr_base_obj->getSvmPtr(), vaddr_base_obj);
  } else {
    // If not parent, but sub-buffer/child, then validate the address range
    vaddr_base_obj = amd::MemObjMap::FindVirtualMemObj(vptr);
    if (vaddr_base_obj == nullptr) {
      LogPrintfError("Cannot find entry in VirtualMemObjMap: %p ", vptr);
      return nullptr;
    }
    assert(vaddr_base_obj->getMemFlags() & CL_MEM_VA_RANGE_AMD);

    size_t offset =
        (reinterpret_cast<address>(vptr) - reinterpret_cast<address>(vaddr_base_obj->getSvmPtr()));
    vaddr_sub_obj =
        new (device_context) amd::Buffer(device_context, CL_MEM_VA_RANGE_AMD, size, vptr);
    vaddr_sub_obj->SetParent(vaddr_base_obj);
    vaddr_sub_obj->setOrigin(offset);

    // This curr_mem_obj->create() does not create an actual memory but stores the memory info
    // with given vptr on ROCr backend.
    if (!vaddr_sub_obj->create(nullptr, kSysMemAlloc, kSkipAlloc, kForceAlloc)) {
      LogError("failed to create a va range mem object");
      vaddr_sub_obj->release();
      return nullptr;
    }

    vaddr_sub_obj->getUserData().deviceId = deviceId;
    vaddr_sub_obj->getUserData().locationType = locationType;

    if (!ValidateVirtualAddressRange(vaddr_base_obj, vaddr_sub_obj)) {
      LogError("Validation failed on address range, returning nullptr");
      vaddr_sub_obj->release();
      return nullptr;
    }
  }

  if (vptr != nullptr) {
    // Assert to make sure that amd::Memory object has set the right ptr.
    guarantee(vptr == (parent ? vaddr_base_obj->getSvmPtr() : vaddr_sub_obj->getSvmPtr()),
              "amd::Memory object does not have the right ptr");
  }

  return parent ? vaddr_base_obj : vaddr_sub_obj;
}

//==================================================================================================
bool Device::DestroyVirtualBuffer(amd::Memory* vaddr_mem_obj) {
  // Argument nullptr check.
  if (vaddr_mem_obj == nullptr || vaddr_mem_obj->getSvmPtr() == nullptr) {
    LogPrintfError("Mem obj passed is nullptr, vaddr_mem_obj: %p ", vaddr_mem_obj);
    return false;
  }

  if (vaddr_mem_obj->parent() != nullptr) {
    // If parent is not nullptr, this is the sub-buffer object.
    amd::Memory* vaddr_base_obj = amd::MemObjMap::FindVirtualMemObj(vaddr_mem_obj->getSvmPtr());
    if (vaddr_base_obj == nullptr) {
      LogPrintfError("Cannot find mem obj for ptr: %p", vaddr_mem_obj->getSvmPtr());
      return false;
    }
    vaddr_base_obj->removeSubBuffer(vaddr_mem_obj);
  }

  return true;
}

//==================================================================================================
amd::Memory* Device::MapMemObjBookkeeping(amd::Memory* phys, void* va_ptr, size_t va_size) const {
  if (phys == nullptr) {
    LogError("MapMemObjBookkeeping: phys is nullptr");
    return nullptr;
  }
  constexpr bool kParent = false;
  return phys->getContext().devices()[0]->CreateVirtualBuffer(
      phys->getContext(), va_ptr, va_size, phys->getUserData().deviceId,
      phys->getUserData().locationType, kParent);
}

//==================================================================================================
void Device::FinalizeMapMemObjBookkeeping(amd::Memory* vaddr_sub_obj, amd::Memory* phys,
                                          void* va_ptr, bool import_vmm_for_interprocess) const {
  assert(vaddr_sub_obj != nullptr);
  assert(phys != nullptr);
  assert(amd::MemObjMap::FindMemObj(va_ptr) == nullptr);
  amd::MemObjMap::AddMemObj(va_ptr, vaddr_sub_obj);
  vaddr_sub_obj->getUserData().phys_mem_obj = phys;
  phys->getUserData().vaddr_mem_obj = vaddr_sub_obj;
  if (import_vmm_for_interprocess && (phys->getMemFlags() & ROCCLR_MEM_INTERPROCESS)) {
    vaddr_sub_obj->setVmmImported(true);
  }
}

//==================================================================================================
void Device::UnmapMemObjBookkeeping(amd::Memory* vaddr_sub_obj, void* va_ptr,
                                    bool destroy_virtual_buffer, bool release_sub_obj) const {
  assert(vaddr_sub_obj != nullptr);
  if (destroy_virtual_buffer) {
    vaddr_sub_obj->getContext().devices()[0]->DestroyVirtualBuffer(vaddr_sub_obj);
  }
  amd::MemObjMap::RemoveMemObj(va_ptr);
  if (vaddr_sub_obj->getUserData().phys_mem_obj != nullptr) {
    vaddr_sub_obj->getUserData().phys_mem_obj->getUserData().vaddr_mem_obj = nullptr;
    vaddr_sub_obj->getUserData().phys_mem_obj = nullptr;
  }
  if (release_sub_obj) {
    // ~Memory releases parent va_ via parent_->release().
    vaddr_sub_obj->release();
  }
}

Device::BlitProgram::~BlitProgram() {
  if (program_ != nullptr) {
    program_->release();
  }
}

// On-disk cache of the built blit program, used by the HIP runtime on Linux.
//
// The blit kernels are compiled from OpenCL C source the first time a queue is created. The code
// object that produces depends on the runtime, the compiler, the device and a few device
// settings, and each cache entry is keyed by those (see BlitCacheFile). Compiling costs several
// milliseconds when Comgr's own cache hits and far more when it does not. Creating the program
// from a saved code object, the way a precompiled HIP module is loaded, skips the compile and
// link steps; Comgr is still used to read the code object's metadata.
//
// ROC_BLIT_PROGRAM_CACHE=0 or AMD_COMGR_CACHE=0 turns the cache off. Entries that have not been
// used for a month are removed when a new one is written.
#if defined(__linux__)
namespace {

constexpr char kBlitCacheMagic[8] = {'R', 'O', 'C', 'B', 'L', 'I', 'T', '1'};

struct BlitCacheHeader {
  char magic[8];
  uint64_t key_check;     //!< Second hash of the key material, from a different starting value
  uint64_t payload_size;  //!< Size of the code object that follows
  uint64_t payload_hash;  //!< Hash of the code object, to catch truncated or damaged files
};

uint64_t Fnv1a64(const void* data, size_t size, uint64_t hash) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; ++i) {
    hash = (hash ^ bytes[i]) * 0x100000001b3ull;
  }
  return hash;
}

//! An entry that was last built or used longer ago than this is removed when another entry is
//! written. Entries go out of use when the runtime or the compiler is replaced.
constexpr time_t kBlitCacheEntryMaxAgeSeconds = 30 * 24 * 60 * 60;

//! An entry that is used is marked as used at most this often, by setting its modification time.
constexpr time_t kBlitCacheTouchIntervalSeconds = 24 * 60 * 60;

//! A temporary file older than this was left behind by a process that died while writing it.
constexpr time_t kBlitCacheTempMaxAgeSeconds = 60 * 60;

//! Appends the path, size and modification time of a loaded library to the key, so that
//! installing a different runtime or compiler build invalidates the cache.
//! @return whether the file could be examined
bool AppendFileIdentity(const char* path, std::string* key) {
  struct stat st;
  if (path == nullptr || ::stat(path, &st) != 0) {
    return false;
  }
  *key += path;
  *key += ':';
  *key += std::to_string(static_cast<unsigned long long>(st.st_size));
  *key += ':';
  *key += std::to_string(static_cast<long long>(st.st_mtim.tv_sec));
  *key += '.';
  *key += std::to_string(static_cast<long long>(st.st_mtim.tv_nsec));
  *key += '\n';
  return true;
}

//! Appends the GNU build ID of a loaded object to the key. Two builds of a library differ in
//! their build ID even when they were installed with the same size and modification time.
//! @return whether the object has a build ID
bool AppendBuildId(const struct dl_phdr_info* info, std::string* key) {
  for (size_t i = 0; i < info->dlpi_phnum; ++i) {
    const auto& segment = info->dlpi_phdr[i];
    if (segment.p_type != PT_NOTE) {
      continue;
    }
    // A note is a header, a name and a descriptor; the last two are padded to the segment's
    // alignment, which is four bytes unless it is eight.
    const size_t pad = (segment.p_align == 8) ? 7 : 3;
    const char* note = reinterpret_cast<const char*>(info->dlpi_addr + segment.p_vaddr);
    const char* const end = note + segment.p_memsz;
    while (static_cast<size_t>(end - note) >= sizeof(::ElfW(Nhdr))) {
      ::ElfW(Nhdr) header;
      memcpy(&header, note, sizeof(header));
      const char* const name = note + sizeof(header);
      const size_t left = static_cast<size_t>(end - name);
      const size_t name_size = (static_cast<size_t>(header.n_namesz) + pad) & ~pad;
      const size_t desc_size = (static_cast<size_t>(header.n_descsz) + pad) & ~pad;
      if (name_size > left || desc_size > left - name_size) {
        break;
      }
      const char* const desc = name + name_size;
      if (header.n_type == NT_GNU_BUILD_ID && header.n_namesz == 4 && memcmp(name, "GNU", 4) == 0 &&
          header.n_descsz != 0) {
        static constexpr char kHex[] = "0123456789abcdef";
        *key += "build-id:";
        for (size_t b = 0; b < header.n_descsz; ++b) {
          const auto byte = static_cast<unsigned char>(desc[b]);
          *key += kHex[byte >> 4];
          *key += kHex[byte & 15];
        }
        *key += '\n';
        return true;
      }
      note = desc + desc_size;
    }
  }
  return false;
}

//! What AppendLibraryIdentity looks for among the loaded objects.
struct LoadedLibraries {
  uintptr_t own_address;  //!< An address inside this runtime
  std::string* key;       //!< Where the identities go
  bool runtime = false;   //!< This runtime was found and identified
  bool comgr = false;     //!< A Comgr library was found and identified
};

//! dl_iterate_phdr callback: appends to the key what identifies this runtime and the Comgr
//! library, and records which of the two it could identify.
int AppendLibraryIdentity(struct dl_phdr_info* info, size_t, void* data) {
  auto* libraries = static_cast<LoadedLibraries*>(data);
  bool is_runtime = false;
  for (size_t i = 0; i < info->dlpi_phnum && !is_runtime; ++i) {
    const auto& segment = info->dlpi_phdr[i];
    const uintptr_t begin = info->dlpi_addr + segment.p_vaddr;
    is_runtime = (segment.p_type == PT_LOAD) && (libraries->own_address >= begin) &&
                 (libraries->own_address - begin < segment.p_memsz);
  }
  const bool is_comgr =
      (info->dlpi_name != nullptr) && (strstr(info->dlpi_name, "amd_comgr") != nullptr);
  if (!is_runtime && !is_comgr) {
    return 0;
  }
  // Either one tells a build of the library from the next; both go in when both are there.
  const bool by_file = AppendFileIdentity(info->dlpi_name, libraries->key);
  const bool by_build_id = AppendBuildId(info, libraries->key);
  if (by_file || by_build_id) {
    libraries->runtime = libraries->runtime || is_runtime;
    libraries->comgr = libraries->comgr || is_comgr;
  }
  return 0;
}

//! The directory holding the cache, created if needed. Empty if there is none to use.
std::string BlitCacheDir() {
  std::string dir = amd::Os::getEnvironment("XDG_CACHE_HOME");
  if (dir.empty()) {
    const std::string home = amd::Os::getEnvironment("HOME");
    if (home.empty()) {
      return std::string();
    }
    dir = home + "/.cache";
  }
  ::mkdir(dir.c_str(), 0700);
  dir += "/rocclr";
  ::mkdir(dir.c_str(), 0700);

  // Only trust a directory that is ours and that nobody else can write to: a code object read
  // from it is run on the device.
  struct stat st;
  if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() ||
      (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    return std::string();
  }
  return dir;
}

//! Reads a cache entry. Returns false unless the file is intact and was made from the same key.
bool ReadBlitCache(const std::string& file, uint64_t key_check, std::vector<char>* image) {
  const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return false;
  }
  bool ok = false;
  struct stat st;
  BlitCacheHeader header;
  if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == ::geteuid() &&
      (st.st_mode & (S_IWGRP | S_IWOTH)) == 0 && static_cast<size_t>(st.st_size) > sizeof(header) &&
      ::read(fd, &header, sizeof(header)) == static_cast<ssize_t>(sizeof(header)) &&
      memcmp(header.magic, kBlitCacheMagic, sizeof(kBlitCacheMagic)) == 0 &&
      header.key_check == key_check &&
      header.payload_size == static_cast<size_t>(st.st_size) - sizeof(header)) {
    image->resize(header.payload_size);
    size_t done = 0;
    while (done < image->size()) {
      const ssize_t n = ::read(fd, image->data() + done, image->size() - done);
      if (n <= 0) break;
      done += static_cast<size_t>(n);
    }
    ok = (done == image->size()) &&
         (Fnv1a64(image->data(), image->size(), 0xcbf29ce484222325ull) == header.payload_hash);
    // Record that the entry is in use, so that PruneBlitCache keeps it.
    if (ok && (::time(nullptr) - st.st_mtime > kBlitCacheTouchIntervalSeconds)) {
      ::futimens(fd, nullptr);
    }
  }
  ::close(fd);
  return ok;
}

//! Writes a cache entry under a temporary name and renames it into place, so that a reader in
//! another process never sees a partial file.
void WriteBlitCache(const std::string& file, uint64_t key_check, const void* image, size_t size) {
  const std::string temp = file + ".tmp." + std::to_string(amd::Os::getProcessId()) + "." +
                           std::to_string(amd::Os::timeNanos());
  const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    return;
  }
  BlitCacheHeader header;
  memcpy(header.magic, kBlitCacheMagic, sizeof(kBlitCacheMagic));
  header.key_check = key_check;
  header.payload_size = size;
  header.payload_hash = Fnv1a64(image, size, 0xcbf29ce484222325ull);

  bool ok = ::write(fd, &header, sizeof(header)) == static_cast<ssize_t>(sizeof(header));
  size_t done = 0;
  while (ok && done < size) {
    const ssize_t n = ::write(fd, static_cast<const char*>(image) + done, size - done);
    if (n <= 0) {
      ok = false;
      break;
    }
    done += static_cast<size_t>(n);
  }
  ok = (::close(fd) == 0) && ok;
  if (!ok || ::rename(temp.c_str(), file.c_str()) != 0) {
    ::unlink(temp.c_str());
  }
}

//! Removes what is no longer of use from the cache directory holding @p file: entries that have
//! not been built or used for kBlitCacheEntryMaxAgeSeconds, and temporary files left behind by
//! processes that died while writing. Only regular files owned by the caller and named like
//! cache entries are touched.
void PruneBlitCache(const std::string& file) {
  const std::string dir_name = file.substr(0, file.rfind('/'));
  DIR* dir = ::opendir(dir_name.c_str());
  if (dir == nullptr) {
    return;
  }
  const int dir_fd = ::dirfd(dir);
  const time_t now = ::time(nullptr);
  while (const struct dirent* entry = ::readdir(dir)) {
    const char* name = entry->d_name;
    if (strncmp(name, "blit-", 5) != 0) {
      continue;
    }
    struct stat st;
    if (::fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode) ||
        st.st_uid != ::geteuid()) {
      continue;
    }
    const bool is_temp = strstr(name, ".tmp.") != nullptr;
    const time_t max_age = is_temp ? kBlitCacheTempMaxAgeSeconds : kBlitCacheEntryMaxAgeSeconds;
    if (now - st.st_mtime > max_age) {
      ::unlinkat(dir_fd, name, 0);
    }
  }
  ::closedir(dir);
}

//! Names the cache entry for this source, these options and this device. Returns an empty string
//! if the cache is not to be used.
std::string BlitCacheFile(const amd::Device& device, const std::string& kernels,
                          const std::string& options, uint64_t* key_check) {
  // The OpenCL runtime adds options taken from the device's properties when it compiles
  // (Program::ProcessOptions), which the key below does not cover, so only HIP uses the cache.
  // A dump of the blit kernels comes from compiling them.
  if (!amd::IS_HIP || !ROC_BLIT_PROGRAM_CACHE || GPU_DUMP_BLIT_KERNELS) {
    return std::string();
  }
  // AMD_COMGR_CACHE=0 is how a user asks for every compilation to be done afresh.
  if (amd::Os::getEnvironment("AMD_COMGR_CACHE") == "0") {
    return std::string();
  }

  // The key covers what a HIP build of the blit program depends on: this runtime, the Comgr
  // library (which carries the compiler and the device libraries), the target, the device
  // settings that device::Program turns into compiler options, the options and the source.
  // A setting that comes to affect how the blit program is compiled has to be added here.
  std::string key = "rocclr blit program\n" AMD_PLATFORM_INFO "\n";
  // An entry must not outlive the runtime or the compiler that built it. If either cannot be
  // identified (Comgr linked in statically or loaded under another name, say), a later build
  // of it would be handed the old code object, so there is no cache.
  LoadedLibraries libraries = {reinterpret_cast<uintptr_t>(&Fnv1a64), &key};
  ::dl_iterate_phdr(AppendLibraryIdentity, &libraries);
  if (!libraries.runtime || !libraries.comgr) {
    return std::string();
  }
  const std::string dir = BlitCacheDir();
  if (dir.empty()) {
    return std::string();
  }
  size_t comgr_major = 0, comgr_minor = 0;
  amd::Comgr::get_version(&comgr_major, &comgr_minor);
  key += std::to_string(comgr_major) + "." + std::to_string(comgr_minor) + "\n";
  key += device.isa().isaName();
  key += device.settings().enableWgpMode_ ? "\nwgp" : "\ncumode";
  key += device.settings().lcWavefrontSize64_ ? "\nwave64\n" : "\nwave32\n";
  key += options;
  key += '\n';
  key += kernels;

  const uint64_t name_hash = Fnv1a64(key.data(), key.size(), 0xcbf29ce484222325ull);
  *key_check = Fnv1a64(key.data(), key.size(), 0x84222325cbf29ce4ull);
  char name[32];
  snprintf(name, sizeof(name), "blit-%016llx", static_cast<unsigned long long>(name_hash));
  return dir + "/" + name;
}

}  // namespace
#endif  // defined(__linux__)

// ================================================================================================
bool Device::BlitProgram::create(amd::Device* device, const std::string& extraKernels,
                                 const std::string& extraOptions) {
  std::vector<amd::Device*> devices{device};
  int32_t retval = CL_SUCCESS;
  std::string kernels(device::BlitLinearSourceCode);
  std::string image_kernels(device::BlitImageSourceCode);

  if (device->info().imageSupport_) {
    kernels += image_kernels;
  }

  if (!extraKernels.empty()) {
    kernels += extraKernels;
  }

  // Options for building all kernels
  std::string opt = "-cl-internal-kernel ";
  if (!extraOptions.empty()) {
    opt += extraOptions;
  }
  if (!GPU_DUMP_BLIT_KERNELS) {
    opt += " -fno-enable-dump";
  }
  if (device->settings().kernel_arg_opt_) {
    opt += " -Wb,-amdgpu-kernarg-preload-count=8 ";
  }
#if DEVICE_ADDRESS_SANITIZER
  opt += " -fsanitize=address ";
#endif

#if defined(__linux__)
  // Start from the code object an earlier process built, if there is one.
  uint64_t cache_key_check = 0;
  const std::string cache_file = BlitCacheFile(*device, kernels, opt, &cache_key_check);
  if (!cache_file.empty()) {
    std::vector<char> image;
    if (ReadBlitCache(cache_file, cache_key_check, &image)) {
      // Build the device program added here, rather than a second one made from the same image.
      constexpr bool kOptionChangeable = false;
      constexpr bool kNewDevProg = false;
      program_ = new Program(*context_, Program::Binary);
      if ((program_ != nullptr) &&
          (program_->addDeviceProgram(*device, image.data(), image.size()) == CL_SUCCESS) &&
          (program_->build(devices, opt.c_str(), nullptr, nullptr, kOptionChangeable,
                           kNewDevProg) == CL_SUCCESS) &&
          program_->load()) {
        return true;
      }
      // The program could not be created from the entry. Build it from source, which writes
      // the entry again. The entry is not deleted here: the failure may have nothing to do with
      // it (memory ran out while loading, say), and every process of this user shares it.
      ClPrint(amd::LOG_INFO, amd::LOG_KERN, "Ignoring unusable blit program cache entry %s",
              cache_file.c_str());
      if (program_ != nullptr) {
        program_->release();
        program_ = nullptr;
      }
    }
  }
#endif

  // Create a program with all blit kernels
  program_ = new Program(*context_, kernels.c_str(), Program::OpenCL_C);
  if (program_ == nullptr) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN, "Program creation for Kernel: %s failed",
            kernels.c_str());
    return false;
  }

  if ((retval = program_->build(devices, opt.c_str(), nullptr, nullptr, GPU_DUMP_BLIT_KERNELS)) !=
      CL_SUCCESS) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN,
             "Build failed for Kernel: %s with error code %d", kernels.c_str(), retval);
    return false;
  }
  if (!program_->load()) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN,
             "Could not load the kernels: %s", kernels.c_str());
    return false;
  }

#if defined(__linux__)
  if (!cache_file.empty()) {
    const device::Program* dev_program = program_->getDeviceProgram(*device);
    if (dev_program != nullptr) {
      const device::Program::binary_t binary = dev_program->binary();
      if ((binary.first != nullptr) && (binary.second != 0)) {
        WriteBlitCache(cache_file, cache_key_check, binary.first, binary.second);
        PruneBlitCache(cache_file);
      }
    }
  }
#endif

  return true;
}

// ================================================================================================
bool Device::init() {
  assert(!Runtime::initialized() && "initialize only once");
  bool ret = false;
  devices_ = nullptr;
  appProfile_.init();

  // Check if GPU_ENABLE_PAL env var is empty string, consider it as default
  const char* gpu_enable_pal_env = getenv("GPU_ENABLE_PAL");
  bool gpu_enable_pal_is_empty_string = (gpu_enable_pal_env != nullptr && gpu_enable_pal_env[0] == '\0');

  // Bug fix: atoi("") returns 0, but empty string should mean "use platform default"
  if (gpu_enable_pal_is_empty_string) {
    if (IS_WINDOWS) {
      // Windows default: PAL path
      GPU_ENABLE_PAL = 1;
    } else {
      // Linux default: ROCr path
      GPU_ENABLE_PAL = 0;
    }
  } else if (IS_WINDOWS && flagIsDefault(GPU_ENABLE_PAL)) {
    // On Windows by default keep PAL path for now, until we completely switch to ROCr backend
    // Without this, roc::Device::init() returns true & disables PAL path in below code
    GPU_ENABLE_PAL = 1;
  }

// IMPORTANT: Note that we are initialiing HSA stack first and then
// GPU stack. The order of initialization is signiicant and if changed
// amd::Device::registerDevice() must be accordingly modified.
#if defined(WITH_HSA_DEVICE)
  if ((GPU_ENABLE_PAL == 0) || (GPU_ENABLE_PAL == 2)) {
    // Return value of roc::Device::init()
    // If returned false, error initializing HSA stack.
    // If returned true, either HSA not installed or HSA stack
    //                   successfully initialized.
    ret = roc::Device::init();
    if (!ret) {
      // abort() commentted because this is the only indication
      // that KFD is not installed.
      // Ignore the failure and assume KFD is not installed.
      // abort();
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_INIT, "KFD is not installed");
      // Disable direct dispatch if ROC initialization wasn't successful
      if (flagIsDefault(AMD_DIRECT_DISPATCH)) {
        AMD_DIRECT_DISPATCH = false;
      }
      GPU_ENABLE_PAL = 1;
    } else {
      // ROC initialization was successful, force direct dispatch
      AMD_DIRECT_DISPATCH = true;
      // Disable PAL path
      GPU_ENABLE_PAL = 0;
    }
    if (!amd::IS_HIP) {
      ret |= roc::NullDevice::init();
    }
    ClPrint(amd::LOG_INFO, amd::LOG_INIT, "ROCr backend initialized");
  }
#endif  // WITH_HSA_DEVICE
#if defined(WITH_PAL_DEVICE)
  if (GPU_ENABLE_PAL != 0) {
    if (GPU_ENABLE_PAL == 1) {
      // PAL path can't support direct dispatch, unless it's forced
      if (flagIsDefault(AMD_DIRECT_DISPATCH)) {
        AMD_DIRECT_DISPATCH = false;
      }
    }
    ret |= PalDeviceLoad();
    ClPrint(amd::LOG_INFO, amd::LOG_INIT, "PAL backend initialized");
  }
#endif  // WITH_PAL_DEVICE
  return ret;
}

// ================================================================================================
void Device::tearDown() {
#if DEVICE_ADDRESS_SANITIZER
  // Scan for device-side leaks before ~Device frees the heap slabs.
  reportAllDeviceMemoryLeaks();
#endif
  if (devices_ != nullptr) {
    // An arena can own a roc::Memory for another device. Release every arena
    // to avoid locking the already destroyed device's VA-cache mutex.
    for (uint i = 0; i < devices_->size(); ++i) {
      Device* device = devices_->at(i);
      if (device != nullptr && device->arena_mem_obj_ != nullptr) {
        device->arena_mem_obj_->release();
        device->arena_mem_obj_ = nullptr;
      }
    }
    for (uint i = 0; i < devices_->size(); ++i) {
      delete devices_->at(i);
    }
    devices_->clear();
    delete devices_;
  }
#if defined(WITH_HSA_DEVICE)
  roc::Device::tearDown();
#endif  // WITH_HSA_DEVICE
#if defined(WITH_PAL_DEVICE)
  if (GPU_ENABLE_PAL != 0) {
    PalDeviceUnload();
  }
#endif  // WITH_PAL_DEVICE
}

Device::Device()
    : settings_(nullptr),
      online_(true),
      activeWait_(false),
      blitProgram_(nullptr),
      context_(nullptr),
      heap_buffer_(nullptr),
      arena_mem_obj_(nullptr),
      initial_heap_buffer_(nullptr),
      vaCacheAccess_(nullptr),
      vaCacheMap_(nullptr),
      index_(0) {
  memset(static_cast<void*>(&info_), '\0', sizeof(info_));
  // By default consider just 1 xcc per device
  info_.numberOfXccs_ = 1;
}

Device::~Device() {
  if (heap_buffer_ != nullptr) {
    delete heap_buffer_;
    heap_buffer_ = nullptr;
  }

  if (initial_heap_buffer_ != nullptr) {
    delete initial_heap_buffer_;
    initial_heap_buffer_ = nullptr;
  }

  if (arena_mem_obj_ != nullptr) {
    arena_mem_obj_->release();
  }

  for (auto memory : hostcall_allocated_memories_) {
    if (memory != nullptr) {
      amd::MemObjMap::RemoveMemObj(
          reinterpret_cast<void*>(memory->getDeviceMemory(*this, false)->virtualAddress()));
      memory->release();
    }
  }

  hostcall_allocated_memories_.clear();

  if (vaCacheMap_) {
    CondLog(vaCacheMap_->size() != 0, "Application didn't unmap all host memory!");
    delete vaCacheMap_;
  }

  delete vaCacheAccess_;
  delete settings_;
  delete[] info_.extensions_;
}

bool Device::ValidateComgr() {
  std::call_once(amd::Comgr::initialized, amd::Comgr::LoadLib);
  return amd::Comgr::IsReady();
}

size_t GetMaxStackSize(const std::string& procName) {
  if (procName.find("gfx9") != std::string::npos || procName.find("gfx8") != std::string::npos) {
    return kMaxStackSize9X;
  } else if (procName.find("gfx11") != std::string::npos ||
             procName.find("gfx10") != std::string::npos) {
    return kMaxStackSize11X;
  } else {
    return kMaxStackSize12X;
  }
}

bool Device::create(const Isa& isa) {
  assert(!vaCacheAccess_ && !vaCacheMap_);
  isa_ = &isa;
  // VA Cache Ops Lock
  vaCacheAccess_ = new std::recursive_mutex();
  if (nullptr == vaCacheAccess_) {
    return false;
  }
  vaCacheMap_ = new std::map<uintptr_t, device::Memory*>();
  if (nullptr == vaCacheMap_) {
    return false;
  }
  // For OpenCl default stack size needs to be set to 16K
  if (!amd::IS_HIP) {
    stack_size_ = 16 * Ki;
  }
  maxStackSize_ = GetMaxStackSize(isa_->processorName());
  return true;
}

void Device::registerDevice() {
  assert(Runtime::singleThreaded() && "this is not thread-safe");

  if (devices_ == nullptr) {
    devices_ = new std::vector<Device*>;
  }

  if (info_.available_) {
    static bool defaultIsAssigned = false;
    if (!defaultIsAssigned && online_) {
      defaultIsAssigned = true;
      info_.type_ |= CL_DEVICE_TYPE_DEFAULT;
    }
  }
  if (isOnline()) {
    for (const auto& dev : devices()) {
      if (dev->isOnline()) {
        index_++;
      }
    }
  }
  devices_->push_back(this);
}

void Device::addVACache(device::Memory* memory) const {
  // Make sure system memory has direct access
  if (memory->isHostMemDirectAccess()) {
    // VA cache access must be serialised
    std::scoped_lock lk(*vaCacheAccess_);
    void* start = memory->owner()->getHostMem();
    size_t offset;
    device::Memory* doubleMap = findMemoryFromVA(start, &offset);

    if (doubleMap == nullptr) {
      // Insert the new entry
      vaCacheMap_->insert(
          std::pair<uintptr_t, device::Memory*>(reinterpret_cast<uintptr_t>(start), memory));
    } else {
      LogError("Unexpected double map() call from the app!");
    }
  }
}

void Device::removeVACache(const device::Memory* memory) const {
  // Make sure system memory has direct access
  if (memory->isHostMemDirectAccess() && memory->owner()) {
    // VA cache access must be serialised
    std::scoped_lock lk(*vaCacheAccess_);
    void* start = memory->owner()->getHostMem();
    vaCacheMap_->erase(reinterpret_cast<uintptr_t>(start));
  }
}

device::Memory* Device::findMemoryFromVA(const void* ptr, size_t* offset) const {
  // VA cache access must be serialised
  std::scoped_lock lk(*vaCacheAccess_);

  uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
  auto it = vaCacheMap_->upper_bound(reinterpret_cast<uintptr_t>(ptr));
  if (it == vaCacheMap_->begin()) {
    return nullptr;
  }

  --it;
  device::Memory* mem = it->second;
  if (key >= it->first && key < (it->first + mem->size())) {
    // ptr is in the range
    *offset = key - it->first;
    return mem;
  }
  return nullptr;
}

bool Device::IsTypeMatching(cl_device_type type, bool offlineDevices) {
  if (!(isOnline() || offlineDevices)) {
    return false;
  }

  return (info_.type_ & type) != 0;
}

std::vector<Device*> Device::getDevices(cl_device_type type, bool offlineDevices) {
  std::vector<Device*> result;

  if (devices_ == nullptr) {
    return result;
  }

  // Create the list of available devices
  for (const auto& it : *devices_) {
    // Check if the device type is matched
    if (it->IsTypeMatching(type, offlineDevices)) {
      result.push_back(it);
    }
  }

  return result;
}

size_t Device::numDevices(cl_device_type type, bool offlineDevices) {
  size_t result = 0;

  if (devices_ == nullptr) {
    return 0;
  }

  for (const auto& it : *devices_) {
    // Check if the device type is matched
    if (it->IsTypeMatching(type, offlineDevices)) {
      ++result;
    }
  }

  return result;
}

bool Device::getDeviceIDs(cl_device_type deviceType, uint32_t numEntries, cl_device_id* devices,
                          uint32_t* numDevices, bool offlineDevices) {
  if (numDevices != nullptr && devices == nullptr) {
    *numDevices = (uint32_t)amd::Device::numDevices(deviceType, offlineDevices);
    return (*numDevices > 0) ? true : false;
  }
  assert(devices != nullptr && "check the code above");

  std::vector<amd::Device*> ret = amd::Device::getDevices(deviceType, offlineDevices);
  if (ret.size() == 0) {
    *not_null(numDevices) = 0;
    return false;
  }

  auto it = ret.cbegin();
  uint32_t count = std::min(numEntries, (uint32_t)ret.size());

  while (count--) {
    *devices++ = as_cl(*it++);
    --numEntries;
  }
  while (numEntries--) {
    *devices++ = (cl_device_id)0;
  }

  *not_null(numDevices) = (uint32_t)ret.size();
  return true;
}


bool Device::enableP2P(amd::Device* ptrDev) {
  assert(ptrDev != nullptr);
  std::scoped_lock lock(lockP2P_);
  Device* peerDev = static_cast<Device*>(ptrDev);
  if (std::find(enabled_p2p_devices_.begin(), enabled_p2p_devices_.end(), peerDev) ==
      enabled_p2p_devices_.end()) {
    enabled_p2p_devices_.push_back(peerDev);
    // Update access to all old allocations
    amd::MemObjMap::UpdateAccess(static_cast<amd::Device*>(this));
  }
  return true;
}

bool Device::disableP2P(amd::Device* ptrDev) {
  assert(ptrDev != nullptr);
  std::scoped_lock lock(lockP2P_);
  Device* peerDev = static_cast<Device*>(ptrDev);
  // if device is present then remove
  auto it = std::find(enabled_p2p_devices_.begin(), enabled_p2p_devices_.end(), peerDev);
  if (it != enabled_p2p_devices_.end()) {
    enabled_p2p_devices_.erase(it);
  }
  return true;
}

bool Device::UpdateStackSize(uint64_t stackSize) {
  if (stackSize > maxStackSize_) {
    return false;
  }
  stack_size_ = amd::alignUp(stackSize, 16);
  return true;
}

bool Device::UpdateInitialHeapSize(uint64_t initialHeapSize) {
  if (initialHeapSize >= info().globalMemSize_) {
    return false;
  }
  initial_heap_size_ = initialHeapSize;
  return true;
}

char* Device::getExtensionString() {
  std::stringstream extStream;
  size_t size;
  char* result = nullptr;

  // Generate the extension string
  for (uint i = 0; i < ClExtTotal; ++i) {
    if (settings().checkExtension(i)) {
      extStream << OclExtensionsString[i];
    }
  }

  size = extStream.str().size() + 1;

  // Create a single string with all extensions
  result = new char[size];
  if (result != nullptr) {
    memcpy(result, extStream.str().data(), (size - 1));
    result[size - 1] = 0;
  }

  return result;
}

// ================================================================================================
bool Device::IpcCreate(void* dev_ptr, size_t* mem_size, char* handle, size_t* mem_offset) const {
  amd::Memory* amd_mem_obj = amd::MemObjMap::FindMemObj(dev_ptr);
  if (amd_mem_obj == nullptr) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "Cannot retrieve amd_mem_obj for dev_ptr: 0x%x", dev_ptr);
    return false;
  }

  // VMM allocations must use hipMemExportToShareableHandle for IPC.
  if (amd_mem_obj->getMemFlags() & CL_MEM_VA_RANGE_AMD) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "IPC is not supported for VMM allocations (dev_ptr: %p)", dev_ptr);
    return false;
  }

  // Get the original pointer from the amd::Memory object
  void* orig_dev_ptr = nullptr;
  if (amd_mem_obj->getSvmPtr() != nullptr) {
    orig_dev_ptr = amd_mem_obj->getSvmPtr();
  } else if (amd_mem_obj->getHostMem() != nullptr) {
    orig_dev_ptr = amd_mem_obj->getHostMem();
  } else {
    ShouldNotReachHere();
  }

  // Check if the dev_ptr is lesser than original dev_ptr
  if (orig_dev_ptr > dev_ptr) {
    // If this happens, then revisit FindMemObj logic
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
            "Original dev_ptr: 0x%x cannot be greater than dev_ptr: 0x%x", orig_dev_ptr, dev_ptr);
    return false;
  }

  // Calculate the memory offset from the original base ptr
  *mem_offset = reinterpret_cast<address>(dev_ptr) - reinterpret_cast<address>(orig_dev_ptr) +
                amd_mem_obj->getOffset();

  *mem_size = amd_mem_obj->getSize();

  auto dev_mem = static_cast<device::Memory*>(amd_mem_obj->getDeviceMemory(*this));
  auto result = dev_mem->ExportHandle(handle);

  return result;
}

// ================================================================================================
bool Device::IpcAttach(const char* handle, size_t mem_size, size_t mem_offset, unsigned int flags,
                       void** dev_ptr) const {
  amd::Memory* amd_mem_obj = nullptr;

  // Create an amd Memory object for the handle
  amd_mem_obj = new (context()) amd::IpcBuffer(context(), flags, mem_offset, mem_size, handle);
  if (amd_mem_obj == nullptr) {
    LogError("failed to create a mem object!");
    return false;
  }

  if (!amd_mem_obj->create(nullptr)) {
    LogError("failed to create a svm hidden buffer!");
    amd_mem_obj->release();
    return false;
  }

  auto mem_obj_exist = amd::MemObjMap::FindMemObj(amd_mem_obj->getSvmPtr());
  if (mem_obj_exist == nullptr) {
    // Add the original mem_ptr to the MemObjMap with newly created amd_mem_obj
    amd::MemObjMap::AddMemObj(amd_mem_obj->getSvmPtr(), amd_mem_obj);
  } else if (mem_obj_exist->ipcShared()) {
    // Stale IPC import at the same VA. The app freed memory on the
    // exporter side and reallocated at the same VA without the importer calling
    // hipIpcCloseMemHandle. Replace the stale object with the new mapping.
    void* old_ptr = mem_obj_exist->getSvmPtr();
    void* new_ptr = amd_mem_obj->getSvmPtr();
    amd::MemObjMap::RemoveIpcHandleMemObj(mem_obj_exist);
    amd::MemObjMap::RemoveMemObj(old_ptr);

    if (old_ptr == new_ptr) {
      // Clear ipcShared to prevent the destructor from calling ipc_memory_detach,
      // which would unmap the new (valid) mapping at this VA.
      mem_obj_exist->setIpcShared(false);
    }
    // Different VA: destructor will call ipc_memory_detach to unmap the old VA.
    mem_obj_exist->release();
    amd::MemObjMap::AddMemObj(new_ptr, amd_mem_obj);
  } else {
    amd_mem_obj->release();
    amd_mem_obj = mem_obj_exist;
    // Memory already exists, just retain the old one.
    amd_mem_obj->retain();
  }

  *dev_ptr = amd_mem_obj->getSvmPtr();

  return true;
}

// ================================================================================================
void Device::IpcDetach(amd::Memory* amd_mem_obj) const {
  // Get the original pointer from the amd::Memory object
  void* orig_dev_ptr = nullptr;
  if (amd_mem_obj->getSvmPtr() != nullptr) {
    orig_dev_ptr = amd_mem_obj->getSvmPtr();
  } else if (amd_mem_obj->getHostMem() != nullptr) {
    orig_dev_ptr = amd_mem_obj->getHostMem();
  } else {
    ShouldNotReachHere();
  }
  if (amd::MemObjMap::FindMemObj(orig_dev_ptr)) {
    amd::MemObjMap::RemoveMemObj(orig_dev_ptr);
  }
}

std::vector<amd::CommandQueue*> Device::getActiveQueues() {
  std::vector<amd::CommandQueue*> result;
  result.reserve(activeQueues.size());

  amd::ScopedLock lock(activeQueuesLock_);
  for (auto it = activeQueues.begin(); it != activeQueues.end(); ++it) {
    if (!it->second) {
      // An inactive queue might have been releeased already, so dereferencing
      // it->first isn't safe
      continue;
    }
    if (it->first->referenceCount() == 0) {
      // It is being terminated in HostQueue::terminate().
      // We should not wait for commands in a queue being terminated.
      it->second = false;
    } else {
      assert(it->second);
      // In case the queue will be destroyed in Stream::Destroy().
      it->first->retain();
      result.push_back(it->first);
    }
  }

  return result;
}

// =================================================================================================
HandleExportResult Device::GetHandleForAddressRange(void* dev_ptr, size_t size, void* handle,
                                                    unsigned long long flags) {
  // Check if the ptr is created through VMM APIs, if true we use different ROCr APIs.
  amd::Memory* amd_base_obj = amd::MemObjMap::FindVirtualMemObj(dev_ptr);
  bool VmmPtr = (amd_base_obj != nullptr) ? true : false;

  // Even if it is VMM ptr, check to make sure the memory is mapped. On hipMalloc'ed ptrs,
  // make sure the memory is allocated.
  amd::Memory* amd_mem_obj = amd::MemObjMap::FindMemObj(dev_ptr);
  if (amd_mem_obj == nullptr) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "Cannot retrieve amd_mem_obj for dev_ptr: %p", dev_ptr);
    return HandleExportResult::kError;
  }
  
  device::Memory* dev_mem = amd_mem_obj->getDeviceMemory(*this);
  return dev_mem->GetFDHandleForMem(dev_ptr, size, VmmPtr, handle, flags);
}

// ================================================================================================
void Device::TrackHostcallMemory(amd::Memory* memory) {
  hostcall_allocated_memories_.push_back(memory);
}

// ================================================================================================
void Device::RemoveHostcallMemory(amd::Memory* memory) {
  auto it =
      std::find(hostcall_allocated_memories_.begin(), hostcall_allocated_memories_.end(), memory);
  if (it != hostcall_allocated_memories_.end()) {
    hostcall_allocated_memories_.erase(it);
  }
}

void Device::ClearHostcallMemories() { hostcall_allocated_memories_.clear(); }

// ================================================================================================
#if DEVICE_ADDRESS_SANITIZER

extern "C" void __asan_report_nonself_leak(uint64_t alloc_pc, uint64_t alloc_size,
                                           int device_id, const char* device_name,
                                           int64_t vma_adjust, int fd,
                                           uint64_t file_extent_size,
                                           uint64_t file_extent_start);

// Helper structures and functions for leak detection.
//
// Symbolization is best-effort: the header records only the allocating PC, resolved via
// the URI recorded when its code object loaded. An unloaded memory:// object resolves to
// "<unavailable>", and a reused address range may resolve to the wrong module. The leak
// itself (size, count, device, PC) is reported regardless.
namespace {
  struct CachedUri {
    amd::Os::FileDesc fd;
    uint64_t offset;
    uint64_t size;
  };

  constexpr uint64_t kAllocMagic = 0xfedcba1ee1abcdefULL;
  constexpr uint32_t kAllocHeaderBytes = 32;
  constexpr size_t   kSlabBytes = 2u * Mi;
  constexpr uint32_t kSlabHeaderBytes = 32;
  constexpr uint32_t kSlabAlign = 4096;
  constexpr uint32_t kMinAlign = 16;
  constexpr uint32_t kAsanShadow = 3;
  constexpr uint8_t  kHeapFreeMagic = 0xfd;
  constexpr uint8_t  kHeapLeftRedzoneMagic = 0xfa;
  constexpr uint64_t kShadowOffset = 0x7FFFFFFF & (~0xFFFULL << kAsanShadow);

  inline uint8_t* memToShadow(uint64_t addr) {
    return reinterpret_cast<uint8_t*>((addr >> kAsanShadow) + kShadowOffset);
  }

  __attribute__((no_sanitize("address")))
  bool scanSlabForLeaks(uint64_t va, device::UriLocator* uriLocator, int devIdx,
                        std::map<std::string, CachedUri>& uriCache) {
    auto base = reinterpret_cast<uint8_t*>(va);
    auto usable = base + kSlabHeaderBytes;
    auto end = base + kSlabBytes;
    bool foundLeak = false;

    for (auto p = usable; p + kAllocHeaderBytes <= end; p += kMinAlign) {
      auto words = reinterpret_cast<uint64_t*>(p);
      if (words[0] != kAllocMagic || words[1] != va)
        continue;

      uint64_t pc  = words[2];
      uint32_t usz = reinterpret_cast<uint32_t*>(p)[7];

      uint64_t ret_addr = reinterpret_cast<uint64_t>(p) + kAllocHeaderBytes;
      uint8_t shadow = *memToShadow(ret_addr);
      if (shadow == kHeapFreeMagic || shadow == kHeapLeftRedzoneMagic)
        continue;

      foundLeak = true;
      auto uri_fd = amd::Os::FDescInit();
      uint64_t offset = 0, size = 0;
      int64_t loadAddrAdjust = 0;
      std::string uriPath;
      if (uriLocator) {
        device::UriLocator::UriInfo uri_info = uriLocator->lookUpUri(pc);
        uriPath = uri_info.uriPath;
        loadAddrAdjust = uri_info.loadAddressDiff;

        auto it = uriCache.find(uriPath);
        if (it != uriCache.end()) {
          uri_fd = it->second.fd;
          offset = it->second.offset;
          size = it->second.size;
        } else {
          auto extent = uriLocator->decodeUriAndGetFd(uri_info, &uri_fd);
          offset = extent.first;
          size = extent.second;
          if (uri_fd != amd::Os::FDescInit()) {
            uriCache[uriPath] = {uri_fd, offset, size};
          }
        }
      }
      __asan_report_nonself_leak(pc, usz, devIdx, "amdgpu",
                                 loadAddrAdjust, uri_fd, size, offset);
    }
    return foundLeak;
  }

  __attribute__((no_sanitize("address")))
  bool scanLargeAllocationForLeaks(uint64_t va, device::UriLocator* uriLocator, int devIdx,
                                    std::map<std::string, CachedUri>& uriCache) {
    auto header = reinterpret_cast<uint64_t*>(va + kSlabAlign - kAllocHeaderBytes);
    if (header[0] != kAllocMagic || header[1] != 0)
      return false;

    uint64_t pc  = header[2];
    uint32_t usz = reinterpret_cast<uint32_t*>(header)[7];
    auto uri_fd = amd::Os::FDescInit();
    uint64_t offset = 0, size = 0;
    int64_t loadAddrAdjust = 0;
    std::string uriPath;
    if (uriLocator) {
      device::UriLocator::UriInfo uri_info = uriLocator->lookUpUri(pc);
      uriPath = uri_info.uriPath;
      loadAddrAdjust = uri_info.loadAddressDiff;

      auto it = uriCache.find(uriPath);
      if (it != uriCache.end()) {
        uri_fd = it->second.fd;
        offset = it->second.offset;
        size = it->second.size;
      } else {
        auto extent = uriLocator->decodeUriAndGetFd(uri_info, &uri_fd);
        offset = extent.first;
        size = extent.second;
        if (uri_fd != amd::Os::FDescInit()) {
          uriCache[uriPath] = {uri_fd, offset, size};
        }
      }
    }
    __asan_report_nonself_leak(pc, usz, devIdx, "amdgpu",
                               loadAddrAdjust, uri_fd, size, offset);
    return true;
  }
}  // anonymous namespace

void Device::reportDeviceMemoryLeaks() {
  if (hostcall_allocated_memories_.empty() && initial_heap_buffer_ == nullptr) {
    return;
  }

  device::UriLocator* uriLocator = createUriLocator();
  int devIdx = static_cast<int>(index());
  bool hasLeaks = false;
  std::map<std::string, CachedUri> uriCache;

  // Scan initial heap buffer if present
  if (initial_heap_buffer_ != nullptr) {
    uint64_t va = initial_heap_buffer_->virtualAddress();
    if (va != 0 && initial_heap_size_ > 0) {
      size_t numSlabs = initial_heap_size_ / kSlabBytes;
      for (size_t i = 0; i < numSlabs; ++i) {
        hasLeaks |= scanSlabForLeaks(va + i * kSlabBytes, uriLocator, devIdx, uriCache);
      }
    }
  }

  // Scan hostcall-allocated memories
  for (auto memory : hostcall_allocated_memories_) {
    if (memory == nullptr) continue;

    device::Memory* dm = memory->getDeviceMemory(*this, false);
    if (dm == nullptr) continue;

    uint64_t va = dm->virtualAddress();
    if (va == 0) continue;

    size_t bufSize = memory->getSize();

    if (bufSize == kSlabBytes) {
      hasLeaks |= scanSlabForLeaks(va, uriLocator, devIdx, uriCache);
    } else {
      hasLeaks |= scanLargeAllocationForLeaks(va, uriLocator, devIdx, uriCache);
    }
  }

  if (hasLeaks) {
    __asan_report_nonself_leak(0, 0, -1, "amdgpu", 0, -1, 0, 0);
  }

  for (const auto& pair : uriCache) {
    amd::Os::CloseFileHandle(pair.second.fd);
  }

  delete uriLocator;
}

void Device::reportAllDeviceMemoryLeaks() {
  if (devices_ == nullptr) {
    return;
  }

  for (uint i = 0; i < devices_->size(); ++i) {
    Device* device = devices_->at(i);
    if (device != nullptr) {
      device->reportDeviceMemoryLeaks();
    }
  }
}

#endif  // DEVICE_ADDRESS_SANITIZER

// ================================================================================================
void Device::AddDevMemObj(const void* k, amd::Memory* memObj) {
  std::unique_lock lock(MemObjMap::AllocatedLock_);
  auto rval = devMemObjMap_.insert({reinterpret_cast<uintptr_t>(k), memObj});
  if (!rval.second) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
            "Device memobj map already has an entry for VA: 0x%llx",
            reinterpret_cast<uintptr_t>(k));
  }
}

// ================================================================================================
void Device::RemoveDevMemObj(const void* k) {
  std::unique_lock lock(MemObjMap::AllocatedLock_);
  devMemObjMap_.erase(reinterpret_cast<uintptr_t>(k));
}

// ================================================================================================
amd::Memory* Device::FindDevMemObj(const void* k, size_t* offset) const {
  uintptr_t key = reinterpret_cast<uintptr_t>(k);
  auto it = devMemObjMap_.upper_bound(key);
  if (it == devMemObjMap_.begin()) {
    return nullptr;
  }

  --it;
  amd::Memory* mem = it->second;
  size_t mem_size = (mem->getMemFlags() & ROCCLR_MEM_PHYMEM)
                        ? sizeof(mem->getUserData().hsa_handle)
                        : mem->getSize();
  if (key >= it->first && key < (it->first + mem_size)) {
    if (offset != nullptr) {
      *offset = key - it->first;
    }
    return mem;
  }
  return nullptr;
}

}  // namespace amd

namespace amd::device {

Settings::Settings() : value_(0) {
  assert((ClExtTotal < (8 * sizeof(extensions_))) && "Too many extensions!");
  extensions_ = 0;
  supportRA_ = true;
  customHostAllocator_ = false;
  waitCommand_ = AMD_OCL_WAIT_COMMAND;
  supportDepthsRGB_ = false;
  fenceScopeAgent_ = AMD_OPT_FLUSH;

  // Amend certain flags for OpenCL
  if (!amd::IS_HIP) {
    if (flagIsDefault(GPU_SINGLE_ALLOC_PERCENT)) {
      GPU_SINGLE_ALLOC_PERCENT = 85;
    }
    if (flagIsDefault(GPU_FORCE_BLIT_COPY_SIZE)) {
      GPU_FORCE_BLIT_COPY_SIZE = 0;
    }
  }

  // Host copies at or below this size run on a shader. The graph code reads it on every backend.
  sdmaCopyThreshold_ = GPU_FORCE_BLIT_COPY_SIZE * Ki;

  gwsInitSupported_ = true;
  groupMemCarveout_ = false;
}

void Memory::saveMapInfo(const void* mapAddress, const amd::Coord3D origin,
                         const amd::Coord3D region, uint mapFlags, bool entire,
                         amd::Image* baseMip) {
  // Map/Unmap must be serialized.
  std::scoped_lock lock(owner()->lockMemoryOps());

  WriteMapInfo info = {};
  WriteMapInfo* pInfo = &info;
  auto it = writeMapInfo_.find(mapAddress);
  if (it != writeMapInfo_.end()) {
    LogWarning("Double map of the same or overlapped region!");
    pInfo = &it->second;
  }

  if (mapFlags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) {
    pInfo->origin_ = origin;
    pInfo->region_ = region;
    pInfo->entire_ = entire;
    pInfo->unmapWrite_ = true;
  }
  if (mapFlags & CL_MAP_READ) {
    pInfo->unmapRead_ = true;
  }
  pInfo->baseMip_ = baseMip;

  // Insert into the map if it's the first region
  if (++pInfo->count_ == 1) {
    writeMapInfo_.insert({mapAddress, info});
  }
}

ClBinary::ClBinary(const amd::Device& dev, BinaryImageFormat bifVer)
    : dev_(dev),
      binary_(nullptr),
      size_(0),
      flags_(0),
      origBinary_(nullptr),
      origSize_(0),
      encryptCode_(0),
      elfIn_(nullptr),
      elfOut_(nullptr),
      format_(bifVer) {}

ClBinary::~ClBinary() {
  release();

  delete elfIn_;
  delete elfOut_;
}

bool ClBinary::setElfTarget() {
  static const uint32_t Target = 21;
  assert(((0xFFFF8000 & Target) == 0) && "ASIC target ID >= 2^15");
  uint16_t elf_target = static_cast<uint16_t>(0x7FFF & Target);
  return elfOut()->setTarget(elf_target);
}

void ClBinary::init(amd::option::Options* optionsObj) {
  // option has higher priority than environment variable.
  if ((flags_ & BinarySourceMask) != BinaryRemoveSource) {
    // set to zero
    flags_ = (flags_ & (~BinarySourceMask));

    flags_ |= (optionsObj->oVariables->BinSOURCE ? BinarySaveSource : BinaryNoSaveSource);
  }

  if ((flags_ & BinaryLlvmirMask) != BinaryRemoveLlvmir) {
    // set to zero
    flags_ = (flags_ & (~BinaryLlvmirMask));

    flags_ |= (optionsObj->oVariables->BinLLVMIR ? BinarySaveLlvmir : BinaryNoSaveLlvmir);
  }

  if ((flags_ & BinaryIsaMask) != BinaryRemoveIsa) {
    // set to zero
    flags_ = (flags_ & (~BinaryIsaMask));
    flags_ |= ((optionsObj->oVariables->BinEXE) ? BinarySaveIsa : BinaryNoSaveIsa);
  }

  if ((flags_ & BinaryASMask) != BinaryRemoveAS) {
    // set to zero
    flags_ = (flags_ & (~BinaryASMask));
    flags_ |= ((optionsObj->oVariables->BinAS) ? BinarySaveAS : BinaryNoSaveAS);
  }
}

void ClBinary::release() {
  if (isBinaryAllocated() && (binary_ != nullptr)) {
    delete[] binary_;
    binary_ = nullptr;
    flags_ &= ~BinaryAllocated;
  }
}

void ClBinary::saveBIFBinary(const char* binaryIn, size_t size) {
  char* image = new char[size];
  memcpy(image, binaryIn, size);

  setBinary(image, size, true);
  return;
}

bool ClBinary::createElfBinary(bool doencrypt, Program::type_t type) {
  release();

  size_t imageSize;
  char* image;
  assert(elfOut_ && "elfOut_ should be initialized in ClBinary::data()");

  // Insert Version string that builds this binary into .comment section
  const device::Info& devInfo = dev_.info();
  std::string buildVerInfo("@(#) ");
  if (devInfo.version_ != nullptr) {
    buildVerInfo.append(devInfo.version_);
    buildVerInfo.append(".  Driver version: ");
    buildVerInfo.append(devInfo.driverVersion_);
  } else {
    // char OpenCLVersion[256];
    // size_t sz;
    // int32_t ret= clGetPlatformInfo(AMD_PLATFORM, CL_PLATFORM_VERSION, 256, OpenCLVersion, &sz);
    // if (ret == CL_SUCCESS) {
    //     buildVerInfo.append(OpenCLVersion, sz);
    // }

    // If CAL is unavailable, just hard-code the OpenCL driver version
    buildVerInfo.append("OpenCL 1.1" AMD_PLATFORM_INFO);
  }

  elfOut_->addSection(amd::Elf::COMMENT, buildVerInfo.data(), buildVerInfo.size());
  switch (type) {
    case Program::TYPE_NONE: {
      elfOut_->setType(ET_NONE);
      break;
    }
    case Program::TYPE_COMPILED: {
      elfOut_->setType(ET_REL);
      break;
    }
    case Program::TYPE_LIBRARY: {
      elfOut_->setType(ET_DYN);
      break;
    }
    case Program::TYPE_EXECUTABLE: {
      elfOut_->setType(ET_EXEC);
      break;
    }
    default:
      assert(0 && "unexpected elf type");
  }

  if (!elfOut_->dumpImage(&image, &imageSize)) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_RESOURCE, "Dump Image failed");
    return false;
  }

  if (tempFile_) {
    std::remove(fname_.c_str());
  }

#if defined(HAVE_BLOWFISH_H)
  if (doencrypt) {
    // Increase the size by 64 to accomodate extra headers
    int outBufSize = (int)(imageSize + 64);
    char* outBuf = new char[outBufSize];
    if (outBuf == nullptr) {
      return false;
    }
    memset(outBuf, '\0', outBufSize);

    int outBytes = 0;
    bool success = amd::oclEncrypt(0, image, imageSize, outBuf, outBufSize, &outBytes);
    delete[] image;
    if (!success) {
      delete[] outBuf;
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_RESOURCE, "Cannot succesfully OCL Encrypt Image");
      return false;
    }
    image = outBuf;
    imageSize = outBytes;
  }
#endif

  setBinary(image, imageSize, true);
  return true;
}

Program::binary_t ClBinary::data() const { return {binary_, size_}; }

Program::finfo_t ClBinary::Datafd() const { return {fdesc_, foffset_}; }

std::string ClBinary::DataURI() const { return uri_; }

bool ClBinary::setBinary(const char* theBinary, size_t theBinarySize, bool allocated,
                         amd::Os::FileDesc fdesc, size_t foffset, std::string uri) {
  release();

  size_ = theBinarySize;
  binary_ = theBinary;
  if (allocated) {
    flags_ |= BinaryAllocated;
  }

  fdesc_ = fdesc;
  foffset_ = foffset;
  uri_ = uri;

  return true;
}

void ClBinary::setFlags(int encryptCode) {
  encryptCode_ = encryptCode;
  if (encryptCode != 0) {
    flags_ = (flags_ & (~(BinarySourceMask | BinaryLlvmirMask | BinaryIsaMask | BinaryASMask)));
    flags_ |= (BinaryRemoveSource | BinaryRemoveLlvmir | BinarySaveIsa | BinaryRemoveAS);
  }
}

bool ClBinary::decryptElf(const char* binaryIn, size_t size, char** decryptBin, size_t* decryptSize,
                          int* encryptCode) {
  *decryptBin = nullptr;
#if defined(HAVE_BLOWFISH_H)
  int outBufSize = 0;
  if (amd::isEncryptedBIF(binaryIn, (int)size, &outBufSize)) {
    char* outBuf = new (std::nothrow) char[outBufSize];
    if (outBuf == nullptr) {
      return false;
    }

    // Decrypt
    int outDataSize = 0;
    if (!amd::oclDecrypt(binaryIn, (int)size, outBuf, outBufSize, &outDataSize)) {
      delete[] outBuf;
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_RESOURCE, "Cannot Decrypt Image");
      return false;
    }

    *decryptBin = reinterpret_cast<char*>(outBuf);
    *decryptSize = outDataSize;
    *encryptCode = 1;
  }
#endif
  return true;
}

bool ClBinary::setElfIn() {
  if (elfIn_) return true;

  if (binary_ == nullptr) {
    return false;
  }
  elfIn_ = new amd::Elf(ELFCLASSNONE, binary_, size_, nullptr, amd::Elf::ELF_C_READ);
  if ((elfIn_ == nullptr) || !elfIn_->isSuccessful()) {
    delete elfIn_;
    elfIn_ = nullptr;
    LogError("Creating input ELF object failed");
    return false;
  }

  return true;
}

void ClBinary::resetElfIn() {
  delete elfIn_;
  elfIn_ = nullptr;
}

bool ClBinary::setElfOut(unsigned char eclass, const char* outFile, bool tempFile) {
  elfOut_ = new amd::Elf(eclass, nullptr, 0, outFile, amd::Elf::ELF_C_WRITE);
  if ((elfOut_ == nullptr) || !elfOut_->isSuccessful()) {
    delete elfOut_;
    elfOut_ = nullptr;
    LogError("Creating output ELF object failed");
    return false;
  }

  fname_ = outFile;
  tempFile_ = tempFile;

  return setElfTarget();
}

void ClBinary::resetElfOut() {
  delete elfOut_;
  elfOut_ = nullptr;
}

bool ClBinary::loadLlvmBinary(std::string& llvmBinary,
                              amd::Elf::ElfSections& elfSectionType) const {
  // Check if current binary already has LLVMIR
  char* section = nullptr;
  size_t sz = 0;
  const amd::Elf::ElfSections SectionTypes[] = {amd::Elf::LLVMIR, amd::Elf::SPIR, amd::Elf::SPIRV};

  for (int i = 0; i < 3; ++i) {
    if (elfIn_->getSection(SectionTypes[i], &section, &sz) && section && sz > 0) {
      llvmBinary.append(section, sz);
      elfSectionType = SectionTypes[i];
      return true;
    }
  }

  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN,
           "Cannot Load LLVM Binary: %s", llvmBinary.c_str());
  return false;
}

bool ClBinary::isSPIR() const {
  char* section = nullptr;
  size_t sz = 0;
  if (elfIn_->getSection(amd::Elf::LLVMIR, &section, &sz) && section && sz > 0) return false;

  if (elfIn_->getSection(amd::Elf::SPIR, &section, &sz) && section && sz > 0) return true;

  return false;
}

bool ClBinary::isSPIRV() const {
  char* section = nullptr;
  size_t sz = 0;

  if (elfIn_->getSection(amd::Elf::SPIRV, &section, &sz) && section && sz > 0) {
    return true;
  }
  return false;
}

}  // namespace amd::device
