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

// Hardware-free tests for amd::smi::IOLink and link discovery.

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <new>

#include "gtest/gtest.h"
#include "rocm_smi/rocm_smi_io_link.h"

namespace {

// No KFD topology has this node, so its link has no properties file on any host.
constexpr uint32_t kMissingNode = 0xfffffffe;

// A link whose Initialize() fails reads zero, not leftover memory, in every
// field.
TEST(RsmiIoLink, FailedInitializeLeavesFieldsZero) {
  alignas(amd::smi::IOLink) unsigned char storage[sizeof(amd::smi::IOLink)];
  std::memset(storage, 0xa5, sizeof(storage));
  // Keeps the fill: the constructor starts the object's lifetime, so the
  // compiler could otherwise drop the memset as a dead store.
  asm volatile("" : : "r"(storage) : "memory");
  auto* link = new (storage) amd::smi::IOLink(kMissingNode, 0, amd::smi::IO_LINK_DIRECTORY);

  EXPECT_NE(link->Initialize(), 0);
  EXPECT_EQ(link->type(), amd::smi::IOLINK_TYPE_UNDEFINED);
  EXPECT_EQ(link->node_from(), 0u);
  EXPECT_EQ(link->node_to(), 0u);
  EXPECT_EQ(link->weight(), 0u);
  EXPECT_EQ(link->min_bandwidth(), 0u);
  EXPECT_EQ(link->max_bandwidth(), 0u);

  link->~IOLink();
}

// A node without the link directory (KFD creates p2p_links only since Linux 6.0)
// gives opendir()'s error instead of a crash.
TEST(RsmiIoLink, MissingLinkDirectoryIsAnError) {
  std::map<uint32_t, std::shared_ptr<amd::smi::IOLink>> links;
  EXPECT_EQ(amd::smi::DiscoverIOLinksPerNode(kMissingNode, &links), ENOENT);
  EXPECT_TRUE(links.empty());
  EXPECT_EQ(amd::smi::DiscoverP2PLinksPerNode(kMissingNode, &links), ENOENT);
  EXPECT_TRUE(links.empty());
}

}  // namespace
