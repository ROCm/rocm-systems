// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "vaapi_decoder": device/partition lookup, visible-device parsing,
// failed initialisation, null arguments.
#include "coverage_extended.h"
#include "internals.h"

void Section_vaapi_decoder() {
  RocJpegVappiDecoder vd(0);
  ANY(vd.GetFirstAvailableDrmNode());
  std::vector<int> vis{0, 1, 2, 3}, none;
  int off = -1;
  for (auto part : {kSpx, kDpx, kTpx, kQpx, kCpx})
    for (const char *name : {"AMD Instinct MI300X", "AMD Instinct MI300A",
                             "AMD Instinct MI308X", "AMD Instinct MI350X"})
      for (uint8_t id : {0, 1, 5})
        for (auto *v : {&vis, &none})
          ANY(vd.GetDrmNodeOffset(name, id, *v, part, off));
  for (const char *bus : {"0000:75:00.0", "0000:AB:00.1", "", "nodots",
                          "no:dots", "a.b", "0000:75:00"})
    ANY(vd.GetRenderNodeBusId(bus));
  for (int css = 0; css <= 9; css++)
    ANY(vd.GetNativeSurfaceFormat(static_cast<ChromaSubsampling>(css)));
  std::vector<int> devs;
  ANY(vd.GetVisibleDevices(devs));
  for (const char *v : {"0,1", "1", "abc", "", "-1", "99999999999", "0,,1"}) {
    setenv("ROCR_VISIBLE_DEVICES", v, 1);
    ANY(vd.GetVisibleDevices(devs));
    unsetenv("ROCR_VISIBLE_DEVICES");
    setenv("HIP_VISIBLE_DEVICES", v, 1);
    ANY(vd.GetVisibleDevices(devs));
    unsetenv("HIP_VISIBLE_DEVICES");
  }
  // initialisation against a missing / wrong render node and with unknown GPU
  // identity
  ANY(vd.InitVAAPI("/dev/dri/renderD999"));
  ANY(vd.InitVAAPI("/dev/null"));
  ANY(vd.InitVAAPI(""));
  {
    RocJpegVappiDecoder v2(0);
    ANY(v2.InitializeDecoder("unknown gpu", 0, "no-such-uuid", "ffff:ff:ff"));
  }
  {
    RocJpegVappiDecoder v3(0);
    ANY(v3.InitializeDecoder("", 0, "", ""));
  }
  {
    RocJpegVappiDecoder v4(3);
    ANY(v4.InitializeDecoder("AMD Instinct MI300X", 3, "x", "y"));
  }
  ANY(vd.GetNumJpegCores());
  ANY(vd.SyncSurface(12345));
  ANY(vd.SetSurfaceAsIdle(12345));
  HipInteropDeviceMem hm{};
  ANY(vd.GetHipInteropMem(12345, hm));
  RocJpegDecodeParams dp{};
  uint32_t sid = 0;
  ANY(vd.SubmitDecode(nullptr, sid, &dp));
  JpegStreamParameters jp{};
  ANY(vd.SubmitDecode(&jp, sid, nullptr));
  ANY(vd.SubmitDecode(&jp, sid, &dp));
  ANY(vd.SubmitDecodeBatched(nullptr, 1, &dp, &sid));
  ANY(vd.SubmitDecodeBatched(&jp, 1, nullptr, &sid));
  ANY(vd.SubmitDecodeBatched(&jp, 0, &dp, &sid));
  ANY(vd.SubmitDecodeBatched(&jp, 1, &dp, nullptr));
  ANY(vd.SubmitDecodeBatched(&jp, 1, &dp, &sid));
}
