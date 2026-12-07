// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

// hfi1 exports a host-wide system image GUID and a per-adapter node GUID.
static inline uint64_t rcclIbAdapterGuid(const char* ibdevPath, uint64_t systemGuid, uint64_t nodeGuid) {
  if (!nodeGuid || !ibdevPath[0]) return systemGuid;
  char path[PATH_MAX], driver[PATH_MAX];
  int n = snprintf(path, sizeof(path), "%s/device/driver", ibdevPath);
  if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) return systemGuid;
  ssize_t len = readlink(path, driver, sizeof(driver) - 1);
  if (len <= 0 || len == (ssize_t)sizeof(driver) - 1) return systemGuid;
  driver[len] = 0;
  const char* name = strrchr(driver, '/');
  return strcmp(name ? name + 1 : driver, "hfi1") == 0 ? nodeGuid : systemGuid;
}
