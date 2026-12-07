#ifndef RCCL_TESTS_COVERAGE_H_
#define RCCL_TESTS_COVERAGE_H_

#include <cstdio>
#include <dlfcn.h>

static inline int flushRcclCoverage() {
  using CoverageWriter = int (*)();
  auto writer = reinterpret_cast<CoverageWriter>(dlsym(RTLD_DEFAULT, "rcclCoverageWriteFile"));
  if (writer == nullptr) return 0;
  const int status = writer();
  if (status != 0) std::fprintf(stderr, "RCCL coverage flush failed: %d\n", status);
  return status != 0;
}

#endif
