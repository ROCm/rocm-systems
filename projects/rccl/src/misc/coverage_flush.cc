/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Exported wrapper around the LLVM source-based coverage profile runtime,
// compiled into librccl.so only when ENABLE_CODE_COVERAGE is on.
//
// librccl.so and the test binaries each statically link libclang_rt.profile.a,
// giving each its own private profile runtime instance. The test binary cannot
// reach librccl's __llvm_profile_write_file via dlsym because the runtime
// symbols have hidden visibility. This default-visibility wrapper lets the
// process-isolated test harness explicitly flush librccl's coverage before
// calling _exit().

#include <cstdlib>
#include <string>
#include <unistd.h>

extern "C" int __llvm_profile_write_file(void);
extern "C" int __llvm_profile_dump(void);
extern "C" void __llvm_profile_set_filename(const char*);

static void refreshProfileFilename() {
  const char* filename = std::getenv("LLVM_PROFILE_FILE");
  if (filename != nullptr) {
    std::string pattern(filename);
    const std::string processId = std::to_string(getpid());
    for (size_t position = pattern.find("%p"); position != std::string::npos;
         position = pattern.find("%p", position + processId.size())) {
      pattern.replace(position, 2, processId);
    }
    __llvm_profile_set_filename(pattern.c_str());
  }
}

extern "C" __attribute__((visibility("default"))) int rcclCoverageWriteFile(void) {
  refreshProfileFilename();
  return __llvm_profile_write_file();
}

extern "C" __attribute__((visibility("default"))) int rcclCoverageFinalize(void) {
  refreshProfileFilename();
  return __llvm_profile_dump();
}
