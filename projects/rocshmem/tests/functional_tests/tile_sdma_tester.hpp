/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#ifndef TILE_SDMA_TESTER_HPP
#define TILE_SDMA_TESTER_HPP

#include <vector>

#include "tester.hpp"

using namespace rocshmem;

// One tile of the shapes tests: a 4-D strided copy between byte offsets of the two buffers.
struct TileSdmaShape {
  int elem_bytes;
  int ext[4];
  int src_s[4];    // elements
  int dst_s[4];    // elements
  size_t src_off;  // bytes
  size_t dst_off;  // bytes
};

class TileSdmaTester : public Tester {
 public:
  // Sweep tiles are SWEEP_ROWS rows of a matrix whose rows are padded past the widest tile.
  static constexpr int SWEEP_ROWS         = 64;
  static constexpr int SWEEP_ROW_PAD      = 32;
  static constexpr size_t SWEEP_MIN_BYTES = SWEEP_ROWS * 16 * sizeof(float);

  explicit TileSdmaTester(TesterArguments args);
  ~TileSdmaTester() override;

  void resetBuffers(uint64_t size) override;
  void launchKernel(dim3 gridSize, dim3 blockSize, int loop, uint64_t size) override;
  void verifyResults(uint64_t size) override;

 private:
  void resetSweep();
  void resetShapes();
  void verifySweep(uint64_t size);
  void verifyShapes();
  size_t numTiles() const;

  uint8_t* buf_a{nullptr};  // owns both symmetric allocations
  uint8_t* buf_b{nullptr};
  uint8_t* source{nullptr};  // points into buf_a or buf_b
  uint8_t* dest{nullptr};
  size_t buf_bytes{0};

  int sweep_pitch{0};  // row pitch in elements
  size_t sweep_slot_elems{0};

  std::vector<TileSdmaShape> shapes;
  TileSdmaShape* shapes_d{nullptr};
  std::vector<uint8_t> shape_src;  // host image of the source buffer
};

#endif  // TILE_SDMA_TESTER_HPP
