// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "batch_groups": batches that hold several images with the same
// surface format and size. DecodeBatched splits a batch into groups of
// num_jpeg_cores images, so on a GPU with one JPEG core every group has one
// image and the grouping code (JpegStreamKey comparison, multi-surface pool
// entries) never runs. The test raises the decoder's core count so the whole
// batch reaches SubmitDecodeBatched at once. Output must match a single-image
// decode.
#include "coverage_extended.h"
#include "internals.h"

namespace {
constexpr int kCopies = 4;

struct Output {
  RocJpegImage img{};
  size_t size[ROCJPEG_MAX_COMPONENT] = {};
  Output(uint32_t width, uint32_t height) {
    for (int c = 0; c < 4; c++) {
      img.pitch[c] = (width * 4 + 255) & ~255u;
      size[c] = size_t(img.pitch[c]) * (height + 16);
      CHECK(hipMalloc(reinterpret_cast<void **>(&img.channel[c]), size[c]) ==
            hipSuccess);
      CHECK(hipMemset(img.channel[c], 0, size[c]) == hipSuccess);
    }
  }
  ~Output() {
    for (auto *c : img.channel)
      if (c)
        (void)hipFree(c);
  }
  Output(const Output &) = delete;
  Bytes Read() const {
    Bytes all;
    for (int c = 0; c < 4; c++) {
      Bytes b(size[c]);
      CHECK(hipMemcpyDtoH(b.data(), img.channel[c], size[c]) == hipSuccess);
      all.insert(all.end(), b.begin(), b.end());
    }
    return all;
  }
};
} // namespace

void Section_batch_groups() {
  RocJpegDecoder d(ROCJPEG_BACKEND_HARDWARE, 0);
  CHECK(d.InitializeDecoder() == ROCJPEG_STATUS_SUCCESS);
  uint32_t &cores = d.jpeg_vaapi_decoder_.current_vcn_jpeg_spec_.num_jpeg_cores;
  const uint32_t real_cores = cores;
  int compared = 0;
  for (const Bytes &b : Images()) {
    RocJpegStreamHandle s[kCopies] = {};
    bool parsed = true;
    for (auto &h : s) {
      CHECK(rocJpegStreamCreate(&h) == ROCJPEG_STATUS_SUCCESS);
      parsed &=
          rocJpegStreamParse(b.data(), b.size(), h) == ROCJPEG_STATUS_SUCCESS;
    }
    uint8_t nc = 0;
    RocJpegChromaSubsampling css;
    uint32_t w[4] = {}, h[4] = {};
    if (parsed &&
        d.GetImageInfo(s[0], &nc, &css, w, h) == ROCJPEG_STATUS_SUCCESS) {
      for (auto fmt : {ROCJPEG_OUTPUT_NATIVE, ROCJPEG_OUTPUT_RGB}) {
        RocJpegDecodeParams p[kCopies] = {};
        for (auto &q : p)
          q.output_format = fmt;
        Output one(w[0], h[0]);
        if (d.Decode(s[0], &p[0], &one.img) != ROCJPEG_STATUS_SUCCESS)
          continue; // not supported by this GPU
        std::vector<std::unique_ptr<Output>> out;
        RocJpegImage imgs[kCopies];
        for (int i = 0; i < kCopies; i++) {
          out.push_back(std::make_unique<Output>(w[0], h[0]));
          imgs[i] = out[i]->img;
        }
        cores = kCopies;
        CHECK(d.DecodeBatched(s, kCopies, p, imgs) == ROCJPEG_STATUS_SUCCESS);
        cores = real_cores;
        const Bytes want = one.Read();
        for (auto &o : out) {
          CHECK(o->Read() == want);
          compared++;
        }
      }
    }
    for (auto &h2 : s)
      rocJpegStreamDestroy(h2);
  }
  CHECK(compared > 0);
}
