/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2026, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */

// Hardware-free tests for amd::smi::KFDNode.

#include <cstdint>
#include <cstring>
#include <new>

#include "gtest/gtest.h"
#include "rocm_smi/rocm_smi_kfd.h"

namespace {

// No KFD topology has this node, so it has no properties file on any host.
constexpr uint32_t kMissingNode = 0xfffffffe;

// KFDNode sets its NUMA fields only when Initialize() finds a CPU link, so they
// must start as the "not found" sentinels, not leftover memory, for the NUMA
// APIs to return RSMI_STATUS_NOT_SUPPORTED. Initialize() of a node that does
// not exist fails before it reads any link, which leaves the defaults.
TEST(RsmiKfdNode, NumaFieldsDefaultToNotFound) {
  alignas(amd::smi::KFDNode) unsigned char storage[sizeof(amd::smi::KFDNode)];
  std::memset(storage, 0xa5, sizeof(storage));
  // Keeps the fill: the constructor starts the object's lifetime, so the
  // compiler could otherwise drop the memset as a dead store.
  asm volatile("" : : "r"(storage) : "memory");
  auto* node = new (storage) amd::smi::KFDNode(kMissingNode);

  EXPECT_NE(node->Initialize(), 0);
  EXPECT_EQ(node->numa_node_number(), amd::smi::kInvalidNumaNode);
  EXPECT_EQ(node->numa_node_weight(), amd::smi::kInvalidNumaNodeWeight);
  EXPECT_EQ(node->numa_node_type(), amd::smi::IOLINK_TYPE_UNDEFINED);

  node->~KFDNode();
}

}  // namespace
