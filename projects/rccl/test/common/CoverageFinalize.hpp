#pragma once

#if defined(RCCL_TEST_CODE_COVERAGE) && RCCL_TEST_CODE_COVERAGE
#include <cstdio>

extern "C" int __llvm_profile_dump(void);
#endif

inline int FinalizeTestCoverage(int testResult) {
#if defined(RCCL_TEST_CODE_COVERAGE) && RCCL_TEST_CODE_COVERAGE
  if (__llvm_profile_dump() != 0) {
    std::fprintf(stderr, "Failed to finalize test coverage\n");
    return testResult != 0 ? testResult : 1;
  }
#endif
  return testResult;
}
