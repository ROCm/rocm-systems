// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "decoder": decoder entry points with null, invalid-format and
// bad-crop arguments that the API layer normally rejects.
#include "coverage_extended.h"
#include "internals.h"

void Section_decoder() {
  const std::vector<Bytes> &imgs = Images();
  CHECK(!imgs.empty());
  // no such device, and the unsupported hybrid backend
  {
    RocJpegDecoder bad(ROCJPEG_BACKEND_HARDWARE, 9999);
    ANY(bad.InitializeDecoder());
  }
  {
    RocJpegDecoder bad(ROCJPEG_BACKEND_HARDWARE, -1);
    ANY(bad.InitializeDecoder());
  }
  {
    RocJpegDecoder hy(ROCJPEG_BACKEND_HYBRID, 0);
    ANY(hy.InitializeDecoder());
  }
  RocJpegDecoder d(ROCJPEG_BACKEND_HARDWARE, 0);
  ANY(d.GetDecoderCaps(nullptr));
  CHECK(d.InitializeDecoder() == ROCJPEG_STATUS_SUCCESS);
  RocJpegDecodeCaps caps{};
  CHECK(d.GetDecoderCaps(&caps) == ROCJPEG_STATUS_SUCCESS);
  ANY(d.GetDecoderCaps(nullptr));
  // null pointers straight into the decoder (the API layer normally rejects
  // these first)
  RocJpegImage img{};
  RocJpegDecodeParams dp{};
  dp.output_format = ROCJPEG_OUTPUT_NATIVE;
  RocJpegStreamHandle sh = nullptr;
  ANY(rocJpegStreamCreate(&sh));
  uint8_t nc;
  RocJpegChromaSubsampling cs;
  uint32_t w[4], h[4];
  ANY(d.GetImageInfo(nullptr, &nc, &cs, w, h));
  ANY(d.GetImageInfo(sh, nullptr, &cs, w, h));
  ANY(d.GetImageInfo(sh, &nc, nullptr, w, h));
  ANY(d.GetImageInfo(sh, &nc, &cs, nullptr, h));
  ANY(d.GetImageInfo(sh, &nc, &cs, w, nullptr));
  ANY(d.GetImageInfo(sh, &nc, &cs, w, h)); // unparsed
  ANY(d.Decode(nullptr, &dp, &img));
  ANY(d.Decode(sh, nullptr, &img));
  ANY(d.Decode(sh, &dp, nullptr));
  ANY(d.Decode(sh, &dp, &img));
  ANY(d.DecodeAsync(nullptr, &dp, &img));
  ANY(d.DecodeAsync(sh, nullptr, &img));
  ANY(d.DecodeAsync(sh, &dp, nullptr));
  ANY(d.DecodeAsync(sh, &dp, &img));
  ANY(d.DecodeSync(nullptr));
  ANY(d.DecodeSync(&img));
  RocJpegStreamHandle arr[1] = {sh};
  ANY(d.DecodeBatched(nullptr, 1, &dp, &img));
  ANY(d.DecodeBatched(arr, 1, nullptr, &img));
  ANY(d.DecodeBatched(arr, 1, &dp, nullptr));
  ANY(d.DecodeBatched(arr, 0, &dp, &img));
  ANY(d.DecodeBatched(arr, -1, &dp, &img));
  ANY(d.DecodeBatched(arr, 1, &dp, &img));
  ANY(d.DecodeBatchedAsync(nullptr, 1, &dp, &img));
  ANY(d.DecodeBatchedAsync(arr, 1, nullptr, &img));
  ANY(d.DecodeBatchedAsync(arr, 1, &dp, nullptr));
  ANY(d.DecodeBatchedAsync(arr, 0, &dp, &img));
  ANY(d.DecodeBatchedAsync(arr, 1, &dp, &img));
  ANY(d.DecodeBatchedSync(nullptr, 1));
  ANY(d.DecodeBatchedSync(&img, 0));
  ANY(d.DecodeBatchedSync(&img, 1));
  rocJpegStreamDestroy(sh);
  // an invalid output format and a bad crop rectangle given directly to the
  // decoder, for each image
  for (auto &b : imgs) {
    RocJpegStreamHandle s = nullptr;
    rocJpegStreamCreate(&s);
    if (rocJpegStreamParse(b.data(), b.size(), s) != ROCJPEG_STATUS_SUCCESS) {
      rocJpegStreamDestroy(s);
      continue;
    }
    d.GetImageInfo(s, &nc, &cs, w, h);
    RocJpegImage out{};
    for (int i = 0; i < 4; i++) {
      out.pitch[i] = (w[0] * 4 + 255) & ~255u;
      (void)hipMalloc((void **)&out.channel[i],
                      size_t(out.pitch[i]) * (h[0] + 16));
    }
    RocJpegStreamHandle a1[1] = {s};
    for (int f : {5, 6, 99, -1}) {
      RocJpegDecodeParams bp{};
      bp.output_format = static_cast<RocJpegOutputFormat>(f);
      ANY(d.Decode(s, &bp, &out));
      ANY(d.DecodeBatched(a1, 1, &bp, &out));
      ANY(d.DecodeAsync(s, &bp, &out));
      ANY(d.DecodeBatchedAsync(a1, 1, &bp, &out));
      ANY(d.DecodeSync(&out));
      ANY(d.DecodeBatchedSync(&out, 1));
    }
    for (int f = 0; f < ROCJPEG_OUTPUT_FORMAT_MAX; f++) {
      RocJpegDecodeParams cp{};
      cp.output_format = static_cast<RocJpegOutputFormat>(f);
      cp.crop_rectangle = {1, 1, int16_t(w[0] - 1), int16_t(h[0] - 1)};
      ANY(d.Decode(s, &cp, &out));
      ANY(d.DecodeBatched(a1, 1, &cp, &out));
      cp.crop_rectangle = {int16_t(w[0] + 5), 0, int16_t(w[0] + 9), 4};
      ANY(d.Decode(s, &cp, &out));
      ANY(d.DecodeBatched(a1, 1, &cp, &out));
    }
    // chroma-height helper with every surface format, including an unknown one
    uint16_t ch = 0;
    for (uint32_t fmt : {uint32_t(VA_FOURCC_NV12), uint32_t(VA_FOURCC_422V),
                         uint32_t(VA_FOURCC_YUY2), uint32_t(VA_FOURCC_444P),
                         uint32_t(VA_FOURCC_Y800), uint32_t(VA_FOURCC_RGBA),
                         uint32_t(VA_FOURCC_RGBP), 0u, 0xDEADBEEFu})
      ANY(d.GetChromaHeight(fmt, 101, ch));
    for (int i = 0; i < 4; i++)
      if (out.channel[i])
        (void)hipFree(out.channel[i]);
    rocJpegStreamDestroy(s);
  }
}
