/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "context.h"
#include "rocr.h"

#include <cstddef>
#include <gmock/gmock.h>

/* Mock implementation of Rocr. Enables unit tests to mock ROCr APIs. */
namespace hipFile {

struct MRocr : Rocr {
    ContextOverride<Rocr> co;
    MRocr() : co{this}
    {
    }
    MOCK_METHOD(void, hsa_memory_copy, (void *dst, const void *src, size_t size), (const, override));
};
}
