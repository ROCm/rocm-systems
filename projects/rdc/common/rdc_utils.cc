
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
#include "common/rdc_utils.h"

#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace amd {
namespace rdc {

bool FileExists(char const* filename) {
  struct stat buf;
  return (stat(filename, &buf) == 0);
}

int ReadFile(std::string path, std::string* retStr, bool chop_newline) {
  std::stringstream ss;
  int ret = 0;

  assert(retStr != nullptr);

  std::ifstream fs;
  fs.open(path);

  if (!fs.is_open()) {
    ret = errno;
    errno = 0;
    return ret;
  }
  ss << fs.rdbuf();
  fs.close();

  *retStr = ss.str();

  if (chop_newline) {
    retStr->erase(std::remove(retStr->begin(), retStr->end(), '\n'), retStr->end());
  }
  return ret;
}

int ReadFile(const char* path, std::string* retStr, bool chop_newline) {
  assert(path != nullptr);
  assert(retStr != nullptr);

  std::string file_path(path);

  return amd::rdc::ReadFile(file_path, retStr, chop_newline);
}

std::vector<GpuPartition> GpuPartitions(const std::vector<uint16_t>& counts,
                                        const std::vector<bool>& available,
                                        const SocketPartitionCount& socket_count) {
  // A GPU's partitions are in a row, including those AMD SMI cannot identify (count 0 here).
  // This rdcd counts each partition 1, so the count of a GPU is read from its first partition
  // instance; `gpu` is the GPU's place in AMD SMI's list of sockets, taken to follow the order
  // of the GPU indexes. An older rdcd gives each partition its GPU's count already, and a GPU
  // that cannot be partitioned (UINT16_MAX) is listed once. A GPU that AMD SMI cannot identify
  // at all has no count to read. If its GPU indexes are at i, the walk passes them, as one
  // socket. If, at an identified GPU index i, the read finds no identified GPU on socket `gpu`
  // (its GPU was passed already, AMD SMI cannot identify it, or RDC leaves the socket out of its
  // list), the walk tries the next socket at the same i. When the GPUs are in different modes or
  // one cannot be partitioned, a GPU index can still get another socket if AMD SMI cannot
  // identify a GPU at all, or if two GPUs next to each other are each listed once with the same
  // count; with an older rdcd, a socket that lists fewer GPU indexes than its count reads as one
  // with a next socket of the same count. `gpu < RDC_MAX_NUM_DEVICES` only bounds the loop: AMD
  // SMI numbers the GPU sockets before its CPU sockets, and a system with that many GPU sockets
  // is not expected.
  assert(available.size() == counts.size());
  const uint32_t count = static_cast<uint32_t>(counts.size());
  // A GPU index past the last socket the walk reaches stays {0, -1}, which shows no partition
  std::vector<GpuPartition> out(count, GpuPartition{0, -1});
  for (uint32_t i = 0, gpu = 0; i < count && gpu < RDC_MAX_NUM_DEVICES; gpu++) {
    const uint16_t own = counts[i];
    uint32_t indexes = 1;  // the GPU indexes of socket `gpu`
    bool partitioned = false;
    if (own > 1 && own != UINT16_MAX) {
      // A GPU listed once, or an older rdcd's partitions of one GPU
      partitioned = true;
      while (indexes < own && i + indexes < count &&
             (counts[i + indexes] == own || !available[i + indexes])) {
        indexes++;
      }
    } else if (own <= 1) {
      uint16_t gpu_count = 0;
      const rdc_status_t status = socket_count(gpu, &gpu_count);
      if (status == RDC_ST_OK && gpu_count > 1 && gpu_count != UINT16_MAX) {
        // Its partitions: the GPU indexes that count 1 or cannot be read, up to its count (at
        // least index i)
        partitioned = true;
        indexes = 0;
        while (indexes < gpu_count && i + indexes < count && counts[i + indexes] <= 1) {
          indexes++;
        }
      } else if (!available[i]) {
        while (i + indexes < count && !available[i + indexes]) {
          indexes++;
        }
      } else if (status == RDC_ST_NOT_FOUND) {
        continue;  // read the next socket for index i
      }
      // Any other result leaves index i a GPU of its own instead of failing discovery: an rdcd
      // from ROCm 10.1 or 10.2 fails this read for a socket on which it lists no GPU, as
      // RDC_ST_UNKNOWN_ERROR.
    }
    for (uint32_t k = 0; k < indexes; k++) {
      out[i + k] = {gpu, partitioned ? static_cast<int32_t>(k) : -1};
    }
    i += indexes;
  }
  return out;
}

bool IsNumber(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), ::isdigit);
}

bool IsIP(const std::string& s) {
  struct sockaddr_in sa;
  int result = inet_pton(AF_INET, s.c_str(), &sa);
  // inet_pton returns 1 on success
  return result == 1;
}

}  // namespace rdc
}  // namespace amd
