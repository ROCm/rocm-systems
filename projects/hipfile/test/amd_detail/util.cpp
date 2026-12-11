/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hipfile.h"
#include "hipfile-warnings.h"
#include "invalid-enum.h"
#include "util.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <type_traits>

using namespace hipFile;

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

namespace {

enum class Wide : std::uint64_t {
    Small = 1,
    Large = 0x0123456789ABCDEF,
};

static_assert(std::is_same_v<decltype(enumBits(hipFileBatchRead)), std::underlying_type_t<hipFileOpcode_t>>);
static_assert(std::is_same_v<decltype(enumBits(Wide::Small)), std::uint64_t>);

TEST(HipFileUtil, EnumBitsReadsAnEnumerator)
{
    const hipFileOpcode_t opcode = hipFileBatchWrite;
    EXPECT_EQ(enumBits(opcode), hipFileBatchWrite);

    const Wide wide = Wide::Large;
    EXPECT_EQ(enumBits(wide), 0x0123456789ABCDEFU);
}

TEST(HipFileUtil, EnumBitsReadsAValueThatIsNotAnEnumerator)
{
    const auto value = static_cast<std::underlying_type_t<hipFileOpcode_t>>(maxEnum<hipFileOpcode_t>());

    // Out of the enum's range, as a C caller could store it
    const hipFileOpcode_t opcode = invalidEnum<hipFileOpcode_t>(value);
    EXPECT_EQ(enumBits(opcode), value);
}

}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
