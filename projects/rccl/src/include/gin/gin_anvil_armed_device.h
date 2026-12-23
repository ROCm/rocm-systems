/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef GIN_ANVIL_ARMED_DEVICE_H_
#define GIN_ANVIL_ARMED_DEVICE_H_

#include <stdint.h>

namespace gin_anvil {
namespace armed {

/**
 * Waits on the current device, up to about 2 s, until the SDMA queue `queueHandle`
 * (sdma_anvil::SdmaQueueDeviceHandle*) has consumed everything up to write index `end`.
 * The queue's read index is read on the GPU, where it is reliably visible.
 * @return 1 when drained, 0 on timeout, -1 on a HIP error.
 */
int waitQueueDrained(void* queueHandle, uint64_t end);

}  // namespace armed
}  // namespace gin_anvil

#endif  // GIN_ANVIL_ARMED_DEVICE_H_
