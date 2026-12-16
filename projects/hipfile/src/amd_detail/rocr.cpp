/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "rocr.h"

#include <hsa/hsa.h>

namespace hipFile {

void
Rocr::hsa_memory_copy(void *dst, const void *src, size_t size) const
{
    const hsa_status_t status = ::hsa_memory_copy(dst, src, size);
    if (status != HSA_STATUS_SUCCESS) {
        throw RuntimeError(static_cast<int>(status));
    }
}

}
