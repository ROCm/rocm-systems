// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "loader": libva loader with missing and wrong ROCM_PATH.
#include "coverage_extended.h"
#include "internals.h"

void Section_loader() {
  ANY(RocJpegVaapiLoader::GetShared());
  const char *saved = std::getenv("ROCM_PATH");
  std::string keep = saved ? saved : "";
  for (const char *rp : {"/nonexistent", "", "/tmp"}) {
    setenv("ROCM_PATH", rp, 1);
    try {
      RocJpegVaapiLoader l;
      ANY(&l);
    } catch (const std::exception &e) {
      ANY(e.what());
    }
  }
  unsetenv("ROCM_PATH");
  try {
    RocJpegVaapiLoader l;
    ANY(&l);
  } catch (const std::exception &e) {
    ANY(e.what());
  }
  if (saved)
    setenv("ROCM_PATH", keep.c_str(), 1);
}
