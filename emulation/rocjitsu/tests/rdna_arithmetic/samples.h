// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Register inputs and digest layout of the RDNA arithmetic captures.

#pragma once

#include "../../lib/arith/tests/common/capture_hash.h"

#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

namespace rdna_capture {

using rocjitsu::arith::test::capture_hash_seed;
using rocjitsu::arith::test::capture_hash_word;

class Form {
public:
  constexpr Form(uint32_t a) : words{a}, length(1) {}
  constexpr Form(uint32_t a, uint32_t b) : words{a, b}, length(2) {}
  constexpr Form(uint32_t a, uint32_t b, uint32_t c) : words{a, b, c}, length(3) {}
  constexpr Form(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : words{a, b, c, d}, length(4) {}
  constexpr Form(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e)
      : words{a, b, c, d, e}, length(5) {}
  uint32_t words[5];
  unsigned length;
  std::span<const uint32_t> encoding() const { return {words, length}; }
};

class Digest {
public:
  uint64_t registers = capture_hash_seed;
  uint64_t trapsts = capture_hash_seed;

  void add(const Form &form) {
    for (auto word : form.encoding()) {
      registers = capture_hash_word(registers, word);
    }
  }
  void add(std::span<const uint32_t> state) {
    for (unsigned i = 0; i < state.size(); ++i) {
      auto &hash = i == 13 ? trapsts : registers;
      hash = capture_hash_word(hash, state[i]);
    }
  }
};

struct Instruction {
  std::string_view name;
  std::initializer_list<Form> forms;
  Digest expected[2]; // Wave32, Wave64
};

// Each wave's state starts with s[16:23], EXEC, VCC, MODE, TRAPSTS, SCC and M0.
// The vector input follows in register order, starting at v0. Save v[0:11] to
// include both VOPD slots, up to eight WMMA results and neighboring registers.
constexpr unsigned kScalarWords = 16;
constexpr unsigned kInputVgprs = 32;
constexpr unsigned kOutputVgprs = 12;
constexpr uint32_t kModeMask = 0x8003ff;
constexpr uint32_t kResourceBase = 0x10000;

inline uint32_t mix(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x7feb352d;
  x = (x ^ (x >> 15)) * 0x846ca68b;
  return x ^ (x >> 16);
}

// Include packed halves, both zeros, normal/subnormal boundaries, infinities,
// quiet and signaling NaNs, and the high words of doubles.
constexpr uint32_t kEdge[] = {
    0,          0x80000000, 1,          0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
    0x3f800000, 0xbf800000, 0x3f000000, 0xbf000000, 0x3f800001, 0x3f7fffff, 0x40000000, 0x40400000,
    0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7f800001, 0xff812345, 0x7fc12345, 0xffc00001,
    0xffffffff, 0x7fffffff, 0x4effffff, 0x4f800000, 0x477ff000, 0x38000000, 0x33000000, 0x33800000,
    0x80000000, 0x00008000, 0x3c000001, 0xbc008001, 0x000103ff, 0x03ff83ff, 0x03ff0400, 0x7c018400,
    0x3c003c00, 0x3c00bc00, 0xbc003800, 0xb800b800, 0x38003c01, 0x80013bff, 0x04004000, 0x7e014200,
    0xfbff7bff, 0x7bfffbff, 0xfc007c00, 0x7c00fc00, 0x7e037c01, 0x7d55fc01, 0x7c017e01, 0xbc00fe01,
    0x7ff00000, 0xfff00000, 0x7ff80001, 0xfff80001, 0x000fffff, 0x00100000, 0x3ff00000, 0xbff00000};

constexpr uint32_t kModes[] = {0x3f0, 0x2f0, 0xf0,     0x1f0,    0x200, 0x250, 0x2a0, 0x2f5,
                               0x2fa, 0x2ff, 0x8002f0, 0x800200, 0x24e, 0x2b1, 0x2c6, 0x239};

inline uint32_t mode(unsigned sample) { return kModes[sample % std::size(kModes)]; }

// Bits 8 (DX10_CLAMP) and 9 (IEEE_MODE) are absent on gfx12.
constexpr uint32_t kGfx11OnlyMode = 0x300;

inline void registers(uint32_t *p, unsigned w, unsigned sample, bool scalar, bool matrix,
                      bool gfx12) {
  const uint32_t seed = mix(sample + 1);
  for (unsigned j = 0; j < 8; j++) {
    p[j] = mix(seed + j);
  }
  if (scalar && sample < std::size(kEdge)) {
    p[4] = kEdge[sample];
    p[6] = kEdge[(sample * 17 + 3) % std::size(kEdge)];
    p[0] = kEdge[(sample * 23 + 7) % std::size(kEdge)];
  }
  // Full, asymmetric, lane 31 only and empty masks. Populate the high raw
  // halves even in Wave32 to exercise instructions that read or preserve them.
  constexpr uint64_t masks[] = {0x81818181a5a5a5a5, 0x55555555aaaaaaaa, 0x80000000, 0};
  const unsigned i = sample % 20;
  const uint64_t active = i < 16 ? UINT64_MAX : masks[i - 16];
  p[8] = uint32_t(active);
  p[9] = w == 64 ? uint32_t(active >> 32) : mix(seed + 31);
  p[10] = mix(seed);
  p[11] = mix(seed + 2);
  p[12] = gfx12 ? mode(sample) & ~kGfx11OnlyMode : mode(sample);
  p[13] = sample % 7 == 6 ? 0x42 : 0;
  p[14] = sample & 1;
  p[15] = 2;
  if (scalar) {
    return;
  }
  for (unsigned r = 0; r < kInputVgprs; r++) {
    for (unsigned lane = 0; lane < w; lane++) {
      // GFX11 WMMA requires A and B replicated every 16 lanes.
      const unsigned l = matrix && !gfx12 && r >= 8 && r < 24 ? lane % 16 : lane;
      const uint32_t x = mix(seed + 64 * r + l);
      uint32_t value = sample % 4 == 3 || l % 32 >= 24 ? x : kEdge[x % std::size(kEdge)];
      if (matrix && gfx12 && r == 24) {
        // Sparse WMMA uses v24 for eight ordered pairs of distinct two-bit indices.
        constexpr uint32_t pairs[] = {4, 8, 12, 9, 13, 14};
        value = 0;
        for (unsigned n = 0; n < 8; ++n) {
          value |= pairs[mix(x + n) % std::size(pairs)] << (4 * n);
        }
      }
      p[kScalarWords + w * r + lane] = value;
    }
  }
}

// One 64-byte triangle node, one 64-byte Box16 and one 128-byte Box32.
inline std::array<uint32_t, 64> nodes() {
  std::array<uint32_t, 64> data{};
  constexpr float vertices[] = {0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 2, 1};
  for (unsigned j = 0; j < std::size(vertices); j++) {
    data[j] = std::bit_cast<uint32_t>(vertices[j]);
  }
  data[15] = 0x09090909;
  for (unsigned i = 0; i < 4; i++) {
    data[16 + i] = data[32 + i] = 8 * i + 16;
    // Box16 bounds [-1,-1,1] .. [1,1,2].
    data[20 + 3 * i] = 0xbc00bc00;
    data[21 + 3 * i] = 0x3c003c00;
    data[22 + 3 * i] = 0x40003c00;
    const float bounds[] = {-1, -1, float(4 - i), 1, 1, float(5 - i)};
    for (unsigned j = 0; j < std::size(bounds); j++) {
      data[36 + 6 * i + j] = std::bit_cast<uint32_t>(bounds[j]);
    }
  }
  // The last child's near Z lies one ULP beyond a unit ray extent.
  // Adjacent samples alternate GROW while keeping that extent fixed.
  data[36 + 3 * 6 + 2] = 0x3f800001;
  data[60] = 0x02000101;
  return data;
}

enum class GraphicsIsa { Gfx10, Gfx11, Gfx12 };

inline void graphics(uint32_t *p, unsigned w, unsigned sample, std::string_view name,
                     GraphicsIsa isa, unsigned length) {
  const bool gfx10 = isa == GraphicsIsa::Gfx10;
  const bool gfx12 = isa == GraphicsIsa::Gfx12;
  auto reg = [&](unsigned r, unsigned l) -> uint32_t & { return p[kScalarWords + r * w + l]; };
  const bool scattered = length > 2;
  p[0] = kResourceBase >> 8;
  p[1] = 0;
  if (name == "IMAGE_GET_LOD") {
    // 64x64 R32_FLOAT with seven mip levels. The first four lanes of v31
    // also supply the sampler in s[32:35].
    if (gfx12) {
      p[1] = (6u << 12) | (22u << 17) | ((sample & 2) << 25) | (3u << 30);
      p[3] = 0x90030fac;
    } else {
      p[1] = (gfx10 ? 0u : 6u << 16) | (22u << 20) | (3u << 30);
      p[3] = 0x90060fac | ((sample & 2) << 12);
    }
    p[2] = 15 | (63 << 14);
    p[4] = p[6] = p[7] = 0;
    p[5] = gfx10 ? 6u << 4 : 0u;
    const unsigned ratio = sample % 5;
    const unsigned filter = ratio ? 3 : 1;
    reg(31, 0) = 2 | (2 << 3) | (2 << 6) | (ratio << 9);
    reg(31, 1) = 4095u << (gfx12 ? 13 : 12);
    reg(31, 2) = (filter << 20) | (filter << 22) | ((sample % 3) << 26) | ((sample & 1) ? 64 : 0);
    reg(31, 3) = 0;
    for (unsigned l = 0; l < w; l++) {
      const unsigned quad = l / 4;
      const float dx =
          quad % 5 == 0 ? 0.0f : float((1 + (sample + quad) % 31) << (quad % 4)) * 0x1p-10f;
      const float dy = quad % 5 == 0 ? 0.0f : float(1 + sample + quad) * 0x1p-9f;
      reg(8, l) = std::bit_cast<uint32_t>(l & 1 ? dx : 0.0f);
      reg(scattered ? 10 : 9, l) = std::bit_cast<uint32_t>(l & 2 ? dy : 0.0f);
    }
    return;
  }
  const bool wide = name == "IMAGE_BVH64_INTERSECT_RAY";
  const bool pointer_flags = !gfx10 && (sample & 2) != 0;
  p[1] |= ((sample % 4) << 23) | ((sample & 4) << 29); // GROW and sorting
  p[2] = 3;
  p[3] = 0x80000000 | ((sample & 1) << 24) | (uint32_t(pointer_flags) << 23);
  const unsigned extent = scattered ? 11 : 9 + wide;
  const unsigned origin = scattered ? 12 : extent + 1;
  const unsigned dir = scattered ? 16 : origin + 3;
  for (unsigned l = 0; l < w; l++) {
    const unsigned tag = (l + sample) % 6;
    reg(8, l) = (tag < 4 ? 0 : tag == 4 ? 8 : 16) | tag;
    if (wide) {
      reg(9, l) = pointer_flags ? (mix(l + sample) & 1023) << 22 : 0;
    }
    reg(extent, l) = std::bit_cast<uint32_t>(float(1 + (sample / 2) % 6));
    reg(origin, l) = std::bit_cast<uint32_t>(float(l % 13) * 0.125f);
    reg(origin + 1, l) = std::bit_cast<uint32_t>(float(l % 5) * 0.25f);
    reg(origin + 2, l) = 0;
    // GFX10.3 lists each operand separately. NSA2 uses packed xyz
    // followed by inverse xyz, and NSA3 uses six FP32 words.
    if (gfx10 && length == 4) {
      reg(dir, l) = 0;
      reg(dir + 1, l) = 0x7c003c00;
      reg(dir + 2, l) = 0x3c007c00;
    } else if (scattered && isa == GraphicsIsa::Gfx11) {
      // GFX11 pairs each direction with its inverse.
      reg(dir, l) = reg(dir + 1, l) = 0x7c000000;
      reg(dir + 2, l) = 0x3c003c00;
    } else {
      reg(dir, l) = reg(dir + 1, l) = 0;
      reg(dir + 2, l) = reg(dir + 5, l) = 0x3f800000;
      reg(dir + 3, l) = reg(dir + 4, l) = 0x7f800000;
    }
  }
}

class Samples {
public:
  unsigned count;
  unsigned in;
  unsigned out;
  std::vector<uint32_t> inputs;

  Samples(unsigned w, bool gfx12, bool scalar, bool matrix = false)
      : count(scalar ? 128 : 20), in(kScalarWords + (scalar ? 0 : kInputVgprs * w)),
        out(kScalarWords + (scalar ? 0 : kOutputVgprs * w)), inputs(count * in) {
    for (unsigned i = 0; i < count; i++) {
      registers(inputs.data() + i * in, w, i, scalar, matrix, gfx12);
    }
  }

  void setup_image(unsigned w, GraphicsIsa isa, const Instruction &inst, const Form &form) {
    for (unsigned i = 0; i < count; i++) {
      uint32_t *p = inputs.data() + i * in;
      registers(p, w, i, false, false, isa == GraphicsIsa::Gfx12);
      graphics(p, w, i, inst.name, isa, form.length);
    }
  }
};
// Most forms reuse the same register file. Graphics forms install their
// descriptors and scatter the vector operands for GFX11 NSA and GFX12 encodings.
class Inputs {
public:
  Samples scalar, vector, matrix, image;
  bool gfx12;
  Inputs(unsigned w, bool gfx12)
      : scalar(w, gfx12, true), vector(w, gfx12, false), matrix(w, gfx12, false, true),
        image(w, gfx12, false), gfx12(gfx12) {}
  Samples &batch(const Instruction &ins) {
    if (ins.name.starts_with("S_") || ins.name.starts_with("V_S_")) {
      return scalar;
    }
    if (ins.name.starts_with(gfx12 ? "V_SWMMAC_" : "V_WMMA_")) {
      return matrix;
    }
    if (ins.name.starts_with("IMAGE_")) {
      return image;
    }
    return vector;
  }
};
} // namespace rdna_capture
