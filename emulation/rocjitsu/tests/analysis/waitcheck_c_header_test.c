// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/rocjitsu.h"

#include <string.h>

int main(void) {
  rj_experimental_waitcheck_options_t options;
  rj_experimental_waitcheck_result_t result;
  if (rj_experimental_waitcheck_options_init(&options, sizeof(options)) !=
      ROCJITSU_STATUS_SUCCESS) {
    return 1;
  }
  if (rj_experimental_waitcheck_result_init(&result, sizeof(result)) != ROCJITSU_STATUS_SUCCESS) {
    return 2;
  }
  if (rj_experimental_waitcheck_analyze(NULL, 0, &options, &result) !=
      ROCJITSU_STATUS_INVALID_ARGUMENT) {
    return 3;
  }
  if (rj_experimental_waitcheck_analyze_kernel(NULL, 0, 0, &options, &result) !=
      ROCJITSU_STATUS_INVALID_ARGUMENT) {
    return 4;
  }
  if (strcmp(rj_experimental_waitcheck_target_name(ROCJITSU_CODE_TARGET_GFX1250), "gfx1250") != 0 ||
      strcmp(rj_experimental_waitcheck_target_name(ROCJITSU_CODE_TARGET_RV64I), "unknown") != 0) {
    return 5;
  }
  if (strcmp(rj_experimental_waitcheck_diagnostic_code_name(
                 ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER),
             "wait-counter") != 0) {
    return 6;
  }
  if (strcmp(rj_experimental_waitcheck_counter_parity_kind_name(
                 ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNKNOWN),
             "unknown") != 0) {
    return 7;
  }
  return 0;
}
