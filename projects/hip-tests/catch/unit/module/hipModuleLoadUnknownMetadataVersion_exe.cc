/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Loads get_function_module.code after changing the minor number of its amdhsa.version
// metadata to one the runtime does not know. Run by
// Unit_hipModuleLoadData_UnknownMetadataVersion_WithLogging with and without AMD_LOG_LEVEL.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

// Exit codes, also used by the test
constexpr int kLoaded = 0;
constexpr int kLoadFailed = 1;
constexpr int kNotPatched = 2;

int main() {
  std::ifstream file("get_function_module.code", std::ios::binary);
  std::vector<char> image((std::istreambuf_iterator<char>(file)),
                          std::istreambuf_iterator<char>());

  // In the code object metadata (MessagePack), amdhsa.version is an array of two small
  // integers: the key is followed by 0x92, the major and the minor number.
  const std::string key = "amdhsa.version";
  constexpr char kArrayOfTwo = static_cast<char>(0x92);
  constexpr char kUnknownMinor = 9;
  int patched = 0;
  for (auto it = std::search(image.begin(), image.end(), key.begin(), key.end());
       it != image.end(); it = std::search(it + 1, image.end(), key.begin(), key.end())) {
    const auto version = it + key.size();
    if (image.end() - version >= 3 && version[0] == kArrayOfTwo && version[1] == 1) {
      version[2] = kUnknownMinor;
      ++patched;
    }
  }
  if (patched == 0) {
    std::cout << "no amdhsa.version metadata found to patch" << std::endl;
    return kNotPatched;
  }

  hipModule_t module = nullptr;
  const hipError_t status = hipModuleLoadData(&module, image.data());
  std::cout << "hipModuleLoadData: " << hipGetErrorName(status) << std::endl;
  if (status != hipSuccess) {
    return kLoadFailed;
  }
  static_cast<void>(hipModuleUnload(module));
  return kLoaded;
}
