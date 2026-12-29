// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "parser": JPEG header parser: truncation at every byte, byte sweep,
// bad segment lengths and dimensions.
#include "coverage_extended.h"
#include "internals.h"

void Section_parser() {
  const std::vector<Bytes> &imgs = Images();
  CHECK(!imgs.empty());
  RocJpegStreamParser p;
  CHECK(!p.ParseJpegStream(nullptr, 10));
  // every Parse* helper rejects a null stream pointer
  p.stream_ = nullptr;
  CHECK(!p.ParseSOI());
  CHECK(!p.ParseSOF());
  CHECK(!p.ParseDQT());
  CHECK(!p.ParseSOS());
  CHECK(!p.ParseDHT());
  CHECK(!p.ParseDRI());
  CHECK(!p.ParseEOI());
  // SOI search on data without one, and on a 1-byte buffer
  uint8_t none[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  p.stream_ = none;
  p.stream_end_ = none + 8;
  CHECK(!p.ParseSOI());
  p.stream_ = none;
  p.stream_end_ = none + 1;
  CHECK(!p.ParseSOI());
  CHECK(!p.ParseJpegStream(none, 8));
  CHECK(!p.ParseJpegStream(none, 0));
  for (auto &src : imgs) {
    size_t hdr = 0;
    for (size_t i = 2; i + 4 < src.size(); i++)
      if (src[i] == 0xFF && src[i + 1] == 0xDA) {
        hdr = i + 4 + ((src[i + 2] << 8) | src[i + 3]);
        break;
      }
    if (!hdr)
      hdr = std::min<size_t>(src.size(), 700);
    auto run = [&](const Bytes &b) {
      RocJpegStreamParser q;
      ANY(q.ParseJpegStream(b.data(), uint32_t(b.size())));
    };
    ANY(p.ParseJpegStream(src.data(), uint32_t(src.size())));
    for (size_t n = 0; n <= hdr + 4 && n <= src.size(); n++)
      run(Bytes(src.begin(), src.begin() + n));
    static const uint8_t vals[] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x0F, 0x10,
                                   0x11, 0x20, 0x41, 0x7F, 0x80, 0xFE, 0xFF};
    for (size_t i = 2; i < hdr; i++)
      for (uint8_t v : vals) {
        if (src[i] == v)
          continue;
        Bytes b = src;
        b[i] = v;
        run(b);
      }
    for (size_t i = 2; i + 4 < hdr; i++)
      if (src[i] == 0xFF && src[i + 1] >= 0xC0 && src[i + 1] != 0xFF)
        for (uint16_t len : {0, 1, 2, 3, 4, 5, 17, 65535}) {
          Bytes b = src;
          b[i + 2] = len >> 8;
          b[i + 3] = len & 0xFF;
          run(b);
        }
    for (size_t i = 2; i + 12 < hdr; i++)
      if (src[i] == 0xFF && (src[i + 1] == 0xC0 || src[i + 1] == 0xC1)) {
        for (auto d : {std::pair<int, int>{65535, 65535},
                       {65535, 1},
                       {1, 65535},
                       {0, 0},
                       {1, 1},
                       {9, 9}}) {
          Bytes b = src;
          b[i + 5] = d.second >> 8;
          b[i + 6] = d.second & 0xFF;
          b[i + 7] = d.first >> 8;
          b[i + 8] = d.first & 0xFF;
          run(b);
        }
        for (int nc : {0, 1, 2, 4, 5, 200}) {
          Bytes b = src;
          b[i + 9] = nc;
          run(b);
        }
      }
    Bytes pre = {0x00, 0x11, 0xFF, 0x00};
    pre.insert(pre.end(), src.begin(), src.end());
    run(pre);
    run(Bytes(300, 0xFF));
    run(Bytes(300, 0x00));
    run(Bytes{0xFF});
    run(Bytes{0xFF, 0xD8});
  }
}
