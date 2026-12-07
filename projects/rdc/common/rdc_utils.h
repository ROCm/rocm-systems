
/*
Copyright (c) 2019 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#ifndef COMMON_RDC_UTILS_H_
#define COMMON_RDC_UTILS_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "rdc/rdc.h"

namespace amd {
namespace rdc {

#ifdef NDEBUG
#define debug_print(fmt, ...) \
  do {                        \
  } while (false)
#else
#define debug_print(fmt, ...)            \
  do {                                   \
    fprintf(stderr, fmt, ##__VA_ARGS__); \
  } while (false)
#endif

bool FileExists(char const* filename);

int ReadFile(std::string path, std::string* retStr, bool chop_newline = false);
int ReadFile(const char* path, std::string* retStr, bool chop_newline = false);

bool IsNumber(const std::string& s);
bool IsIP(const std::string& s);

// A GPU index's socket, and its partition there; -1 when the socket is not partitioned.
// RDC's partition ID g<socket>.<partition> names it.
struct GpuPartition {
  uint32_t socket;
  int32_t partition;
};

// rdc_get_num_partition() of a socket's first partition instance: the socket's partition count.
using SocketPartitionCount = std::function<rdc_status_t(uint32_t socket, uint16_t* count)>;

// Each GPU index's socket and partition. RDC lists GPU indexes socket by socket, a partitioned
// socket's partitions in a row, and reports no index's socket. `counts` holds
// rdc_get_num_partition() for each GPU index (1 for each partition on an rdcd that lists them;
// an older rdcd gives each its socket's count) and `available`, of the same length, whether AMD
// SMI identifies it (if not, its count is not read). The socket numbers are AMD SMI's, which
// partition IDs (gS.P) use: AMD SMI lists the GPUs' sockets first, in this order, and any CPU
// sockets after them.
std::vector<GpuPartition> GpuPartitions(const std::vector<uint16_t>& counts,
                                        const std::vector<bool>& available,
                                        const SocketPartitionCount& socket_count);

}  // namespace rdc
}  // namespace amd

#endif  // COMMON_RDC_UTILS_H_
