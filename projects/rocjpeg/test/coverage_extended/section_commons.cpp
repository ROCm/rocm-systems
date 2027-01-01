// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "commons": logger, exception, CHECK_* macros and the handle classes.
#include "coverage_extended.h"
#include "internals.h"

void Section_commons() {
  RocJpegLogger lg(3);
  CHECK(lg.GetLogLevel() == 3);
  RocJpegLogger hi(99);
  CHECK(hi.GetLogLevel() == kRocJpegLogLevelMax);
  RocJpegLogger lo(-5);
  CHECK(lo.GetLogLevel() == 0);
  lg.SetLogLevel(1);
  CHECK(lg.GetLogLevel() == 1);
  lg.SetLogLevel(100);
  CHECK(lg.GetLogLevel() == kRocJpegLogLevelMax);
  lg.AlwaysLog("unit test: AlwaysLog");
  try {
    THROW("unit test");
  } catch (const RocJpegException &e) {
    CHECK(std::string(e.what()).find("unit test") != std::string::npos);
  }
  try {
    throw RocJpegException("plain");
  } catch (const std::exception &e) {
    CHECK(std::string(e.what()) == "plain");
  }
  // the CHECK_* macros return from the enclosing function on failure
  auto vaapi = []() -> RocJpegStatus {
    CHECK_VAAPI(1);
    return ROCJPEG_STATUS_SUCCESS;
  };
  CHECK(vaapi() != ROCJPEG_STATUS_SUCCESS);
  auto hip = []() -> RocJpegStatus {
    CHECK_HIP(hipErrorInvalidValue);
    return ROCJPEG_STATUS_SUCCESS;
  };
  CHECK(hip() != ROCJPEG_STATUS_SUCCESS);
  auto rj = [] {
    CHECK_ROCJPEG(ROCJPEG_STATUS_INVALID_PARAMETER);
    return ROCJPEG_STATUS_SUCCESS;
  };
  CHECK(rj() == ROCJPEG_STATUS_INVALID_PARAMETER);
  RocJpegStreamParserHandle sh;
  CHECK(sh.NoError());
  sh.CaptureError("boom");
  CHECK(!sh.NoError());
  CHECK(std::string(sh.ErrorMsg()) == "boom");
  RocJpegDecoderHandle dh(ROCJPEG_BACKEND_HARDWARE, 0);
  CHECK(dh.NoError());
  dh.CaptureError("bang");
  CHECK(!dh.NoError());
  CHECK(std::string(dh.ErrorMsg()) == "bang");
}
