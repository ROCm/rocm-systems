/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#ifndef TILE_SHAPES_TESTER_HPP
#define TILE_SHAPES_TESTER_HPP

#include <vector>

#include "tester.hpp"

using namespace rocshmem;

// One tile: a 4-D strided copy between byte offsets of the two buffers.
struct TileShape {
  int elem_bytes;
  int ext[4];
  int src_s[4];    // elements
  int dst_s[4];    // elements
  size_t src_off;  // bytes
  size_t dst_off;  // bytes
};

class TileShapesTester : public Tester {
 public:
  explicit TileShapesTester(TesterArguments args);
  ~TileShapesTester() override;

  void resetBuffers(uint64_t size) override;
  void launchKernel(dim3 gridSize, dim3 blockSize, int loop, uint64_t size) override;
  void verifyResults(uint64_t size) override;

 private:
  uint8_t* buf_a{nullptr};  // owns both symmetric allocations
  uint8_t* buf_b{nullptr};
  uint8_t* source{nullptr};  // points into buf_a or buf_b
  uint8_t* dest{nullptr};
  size_t buf_bytes{0};

  std::vector<TileShape> shapes;
  TileShape* shapes_d{nullptr};
  std::vector<uint8_t> shape_src;  // host image of the source buffer
};

#endif  // TILE_SHAPES_TESTER_HPP
