/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef CATCH_UNIT_DEVICE_HIPIPCMEMHANDLETEST_HH_
#define CATCH_UNIT_DEVICE_HIPIPCMEMHANDLETEST_HH_

namespace HipTest {

enum class IpcMemHandleScenario { openInTwoContexts, closeReferenceCounting };

constexpr const char* ipcMemHandleScenarioArg(IpcMemHandleScenario scenario) {
  return scenario == IpcMemHandleScenario::openInTwoContexts ? "open-in-two-contexts"
                                                             : "close-reference-counting";
}

}  // namespace HipTest

#endif  // CATCH_UNIT_DEVICE_HIPIPCMEMHANDLETEST_HH_
