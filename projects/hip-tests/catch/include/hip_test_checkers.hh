/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once
#include "hip_test_common.hh"
#include "hip_array_common.hh"
#include <iostream>
#include <fstream>
#include <regex>
#include <type_traits>
#define TOL 0.001
#define guarantee(cond, str)                                                                       \
  {                                                                                                \
    if (!(cond)) {                                                                                 \
      INFO("guarantee failed: " << str);                                                           \
      abort();                                                                                     \
    }                                                                                              \
  }


namespace HipTest {
template <typename T>
size_t checkVectors(T* A, T* B, T* Out, size_t N, T (*F)(T a, T b), bool expectMatch = true,
                    bool reportMismatch = true) {
  size_t mismatchCount = 0;
  size_t firstMismatch = 0;
  size_t mismatchesToPrint = 10;
  for (size_t i = 0; i < N; i++) {
    T expected = F(A[i], B[i]);
    if (std::fabs(Out[i] - expected) > TOL) {
      if (mismatchCount == 0) {
        firstMismatch = i;
      }
      mismatchCount++;
      if ((mismatchCount <= mismatchesToPrint) && expectMatch) {
        INFO("Mismatch at " << i << " Computed: " << Out[i] << " Expected: " << expected);
        CHECK(false);
      }
    }
  }

  if (reportMismatch) {
    bool ok = expectMatch ? (mismatchCount == 0) : (mismatchCount != 0);
    if (!ok) {
      if (expectMatch) {
        UNSCOPED_INFO(mismatchCount << " Mismatches. First Mismatch at index : " << firstMismatch);
      } else {
        UNSCOPED_INFO("Expected Mismatch but not found any");
      }
    }
    if (!ok || canCountAssertion()) {
      REQUIRE(ok);
    }
  }

  return mismatchCount;
}

// Thread-safe variant of checkVectors to be called from multi thread tests.
// Call HIP_CHECK_THREAD_FINALIZE() after join.
template <typename T>
void checkVectorsT(T* A, T* B, T* Out, size_t N, T (*F)(T a, T b), bool expectMatch = true,
                   bool reportMismatch = true) {
  size_t mismatchCount = 0;
  size_t firstMismatch = 0;
  size_t mismatchesToPrint = 10;
  for (size_t i = 0; i < N; i++) {
    T expected = F(A[i], B[i]);
    if (std::fabs(Out[i] - expected) > TOL) {
      if (mismatchCount == 0) {
        firstMismatch = i;
      }
      mismatchCount++;
      if ((mismatchCount <= mismatchesToPrint) && expectMatch) {
        INFO_THREAD("Mismatch at " << i << " Computed: " << Out[i] << " Expected: " << expected);
        CHECK_THREAD(false);
      }
    }
  }

  if (reportMismatch) {
    bool ok = expectMatch ? (mismatchCount == 0) : (mismatchCount != 0);
    if (!ok) {
      if (expectMatch) {
        INFO_THREAD(mismatchCount << " Mismatches. First Mismatch at index : " << firstMismatch);
      } else {
        INFO_THREAD("Expected Mismatch but not found any");
      }
    }
    CHECK_THREAD(ok);
  }
}
template <typename T>  // pointer type
bool checkArray(T* hData, T* hOutputData, size_t width, size_t height, size_t depth = 1) {
  // CHECK runs on a match too, so callers that ignore the result still count it.
  size_t total = width * height * depth;
  size_t offset = 0;
  while (offset < total && isEqual(hData[offset], hOutputData[offset])) {
    offset++;
  }
  bool match = (offset == total);
  if (!match) {
    size_t i = offset / (width * height);
    size_t j = (offset / width) % height;
    size_t k = offset % width;
    UNSCOPED_INFO("Mismatch at [" << i << "," << j << "," << k << "]:" << getString(hData[offset])
                                  << "----" << getString(hOutputData[offset]));
  }
  if (!match || canCountAssertion()) {
    CHECK(match);
  }
  return match;
}

template <typename T>
size_t checkVectorADD(T* A_h, T* B_h, T* result_H, size_t N, bool expectMatch = true,
                      bool reportMismatch = true) {
  return checkVectors<T>(
      A_h, B_h, result_H, N, [](T a, T b) { return a + b; }, expectMatch, reportMismatch);
}

// Thread-safe variant of checkVectorADD to be called from multi thread tests.
// Call HIP_CHECK_THREAD_FINALIZE() after join.
template <typename T>
void checkVectorADDT(T* A_h, T* B_h, T* result_H, size_t N, bool expectMatch = true,
                     bool reportMismatch = true) {
  checkVectorsT<T>(
      A_h, B_h, result_H, N, [](T a, T b) { return a + b; }, expectMatch, reportMismatch);
}

template <typename T>
size_t checkVectorSUB(T* A_h, T* B_h, T* result_H, size_t N, bool expectMatch = true,
                      bool reportMismatch = true) {
  return checkVectors<T>(
      A_h, B_h, result_H, N, [](T a, T b) { return a - b; }, expectMatch, reportMismatch);
}

template <typename T>
void checkTest(T* expected_H, T* result_H, size_t N, bool expectMatch = true) {
  checkVectors<T>(
      expected_H, expected_H, result_H, N,
      [](T a, T b) {
        guarantee(a == b, "Both values should be equal");
        return a;
      },
      expectMatch);
}


// Setters and Memory Management

template <typename T> void setDefaultData(size_t numElements, T* A_h, T* B_h, T* C_h) {
  // Initialize the host data:

  for (size_t i = 0; i < numElements; i++) {
    if (std::is_same<T, int>::value || std::is_same<T, unsigned int>::value) {
      if (A_h) A_h[i] = 3;
      if (B_h) B_h[i] = 4;
      if (C_h) C_h[i] = 5;
    } else if (std::is_same<T, char>::value || std::is_same<T, unsigned char>::value) {
      if (A_h) A_h[i] = 'a';
      if (B_h) B_h[i] = 'b';
      if (C_h) C_h[i] = 'c';
    } else {
      if (A_h) A_h[i] = 3.146f + i;
      if (B_h) B_h[i] = 1.618f + i;
      if (C_h) C_h[i] = 1.4f + i;
    }
  }
}

template <typename T>
bool initArraysForHost(T** A_h, T** B_h, T** C_h, size_t N, bool usePinnedHost = false) {
  size_t Nbytes = N * sizeof(T);

  if (usePinnedHost) {
    if (A_h) {
      HIP_CHECK(hipHostMalloc((void**)A_h, Nbytes));
    }
    if (B_h) {
      HIP_CHECK(hipHostMalloc((void**)B_h, Nbytes));
    }
    if (C_h) {
      HIP_CHECK(hipHostMalloc((void**)C_h, Nbytes));
    }
  } else {
    if (A_h) {
      *A_h = (T*)malloc(Nbytes);
      REQUIRE(*A_h != nullptr);
    }

    if (B_h) {
      *B_h = (T*)malloc(Nbytes);
      REQUIRE(*B_h != nullptr);
    }

    if (C_h) {
      *C_h = (T*)malloc(Nbytes);
      REQUIRE(*C_h != nullptr);
    }
  }

  setDefaultData(N, A_h ? *A_h : nullptr, B_h ? *B_h : nullptr, C_h ? *C_h : nullptr);
  return true;
}

template <typename T>
bool initArrays(T** A_d, T** B_d, T** C_d, T** A_h, T** B_h, T** C_h, size_t N,
                bool usePinnedHost = false) {
  size_t Nbytes = N * sizeof(T);

  if (A_d) {
    HIP_CHECK(hipMalloc(A_d, Nbytes));
  }
  if (B_d) {
    HIP_CHECK(hipMalloc(B_d, Nbytes));
  }
  if (C_d) {
    HIP_CHECK(hipMalloc(C_d, Nbytes));
  }

  return initArraysForHost(A_h, B_h, C_h, N, usePinnedHost);
}

// Threaded version of setDefaultData to be called from multi thread tests
// Call HIP_CHECK_THREAD_FINALIZE after joining
template <typename T> void setDefaultDataT(size_t numElements, T* A_h, T* B_h, T* C_h) {
  // Initialize the host data:

  for (size_t i = 0; i < numElements; i++) {
    if (std::is_same<T, int>::value || std::is_same<T, unsigned int>::value) {
      if (A_h) A_h[i] = 3;
      if (B_h) B_h[i] = 4;
      if (C_h) C_h[i] = 5;
    } else if (std::is_same<T, char>::value || std::is_same<T, unsigned char>::value) {
      if (A_h) A_h[i] = 'a';
      if (B_h) B_h[i] = 'b';
      if (C_h) C_h[i] = 'c';
    } else {
      if (A_h) A_h[i] = 3.146f + i;
      if (B_h) B_h[i] = 1.618f + i;
      if (C_h) C_h[i] = 1.4f + i;
    }
  }
}

// Threaded version of initArraysForHost to be called from multi thread tests
// Call HIP_CHECK_THREAD_FINALIZE after joining
template <typename T>
void initArraysForHostT(T** A_h, T** B_h, T** C_h, size_t N, bool usePinnedHost = false) {
  size_t Nbytes = N * sizeof(T);

  if (usePinnedHost) {
    if (A_h) {
      HIP_CHECK_THREAD(hipHostMalloc((void**)A_h, Nbytes));
    }
    if (B_h) {
      HIP_CHECK_THREAD(hipHostMalloc((void**)B_h, Nbytes));
    }
    if (C_h) {
      HIP_CHECK_THREAD(hipHostMalloc((void**)C_h, Nbytes));
    }
  } else {
    if (A_h) {
      *A_h = (T*)malloc(Nbytes);
      REQUIRE_THREAD(*A_h != nullptr);
    }

    if (B_h) {
      *B_h = (T*)malloc(Nbytes);
      REQUIRE_THREAD(*B_h != nullptr);
    }

    if (C_h) {
      *C_h = (T*)malloc(Nbytes);
      REQUIRE_THREAD(*C_h != nullptr);
    }
  }

  setDefaultDataT(N, A_h ? *A_h : nullptr, B_h ? *B_h : nullptr, C_h ? *C_h : nullptr);
}

// Threaded version of initArrays to be called from multi thread tests
// Call HIP_CHECK_THREAD_FINALIZE after joining
template <typename T>
void initArraysT(T** A_d, T** B_d, T** C_d, T** A_h, T** B_h, T** C_h, size_t N,
                 bool usePinnedHost = false) {
  size_t Nbytes = N * sizeof(T);

  if (A_d) {
    HIP_CHECK_THREAD(hipMalloc(A_d, Nbytes));
  }
  if (B_d) {
    HIP_CHECK_THREAD(hipMalloc(B_d, Nbytes));
  }
  if (C_d) {
    HIP_CHECK_THREAD(hipMalloc(C_d, Nbytes));
  }

  initArraysForHostT(A_h, B_h, C_h, N, usePinnedHost);
}

// Threaded version of freeArraysForHost to be called from multi thread tests
// Call HIP_CHECK_THREAD_FINALIZE after joining
template <typename T> void freeArraysForHostT(T* A_h, T* B_h, T* C_h, bool usePinnedHost) {
  if (usePinnedHost) {
    if (A_h) {
      HIP_CHECK_THREAD(hipHostFree(A_h));
    }
    if (B_h) {
      HIP_CHECK_THREAD(hipHostFree(B_h));
    }
    if (C_h) {
      HIP_CHECK_THREAD(hipHostFree(C_h));
    }
  } else {
    if (A_h) {
      free(A_h);
    }
    if (B_h) {
      free(B_h);
    }
    if (C_h) {
      free(C_h);
    }
  }
}

template <typename T> bool freeArraysForHost(T* A_h, T* B_h, T* C_h, bool usePinnedHost) {
  if (usePinnedHost) {
    if (A_h) {
      HIP_CHECK(hipHostFree(A_h));
    }
    if (B_h) {
      HIP_CHECK(hipHostFree(B_h));
    }
    if (C_h) {
      HIP_CHECK(hipHostFree(C_h));
    }
  } else {
    if (A_h) {
      free(A_h);
    }
    if (B_h) {
      free(B_h);
    }
    if (C_h) {
      free(C_h);
    }
  }
  return true;
}

template <typename T>
void freeArraysT(T* A_d, T* B_d, T* C_d, T* A_h, T* B_h, T* C_h, bool usePinnedHost) {
  if (A_d) {
    HIP_CHECK_THREAD(hipFree(A_d));
  }
  if (B_d) {
    HIP_CHECK_THREAD(hipFree(B_d));
  }
  if (C_d) {
    HIP_CHECK_THREAD(hipFree(C_d));
  }

  freeArraysForHostT(A_h, B_h, C_h, usePinnedHost);
}

template <typename T>
bool freeArrays(T* A_d, T* B_d, T* C_d, T* A_h, T* B_h, T* C_h, bool usePinnedHost) {
  if (A_d) {
    HIP_CHECK(hipFree(A_d));
  }
  if (B_d) {
    HIP_CHECK(hipFree(B_d));
  }
  if (C_d) {
    HIP_CHECK(hipFree(C_d));
  }

  return freeArraysForHost(A_h, B_h, C_h, usePinnedHost);
}

template <typename T>
static bool assemblyFile_Verification(std::string assemfilename, std::string inst) {
  std::string filePath = "./catch/unit/deviceLib/";
  bool result = false;
  std::string filename;
  filename = filePath + assemfilename;
  std::ifstream file(filename.c_str(), std::ios::out);
  if (file) {
    std::string line;
    int line_pos = 0, start_pos = 0;
    int last_pos = 0;
    int start_match = 0;
    while (getline(file, line)) {
      line_pos++;
      if ((std::is_same<T, float>::value)) {
        if (!start_pos && std::regex_search(line, std::regex("Begin function (.*)AtomicCheck"))) {
          start_pos = line_pos;
        }
        if (!last_pos && std::regex_search(line, std::regex(".Lfunc_end0-(.*)AtomicCheck"))) {
          last_pos = line_pos;
          break;
        }
      } else {
        if ((start_match != 2) &&
            std::regex_search(line, std::regex("Begin function (.*)AtomicCheck"))) {
          start_match++;
          if (start_match == 2) start_pos = line_pos;
        }
        if (!last_pos && std::regex_search(line, std::regex("func_end1-(.*)AtomicCheck"))) {
          last_pos = line_pos;
          break;
        }
      }
      if (start_pos) {
        result = std::regex_search(line, std::regex(inst));
        if (result) break;
      }
    }
  } else {
    result = true;
    HIP_SKIP_TEST("expected assembly file not found.");
  }
  return result;
}

/*
An unsafe FP atomic add on fine-grained (hipHostMallocCoherent) memory is undefined behaviour.
amd_hip_unsafe_atomics.h declares these intrinsics no_fine_grained_memory and states that passing
a fine-grained allocation "will result in undefined behavior and is not supported", so the add may
or may not be applied and no device is required to pick either outcome. Deliberately do not key
the expectation off gcnArchName: an observed result on one ASIC is not a contract, and a compiler
could flip it without any device changing.

So accept either outcome on every device, and fail on any third value. Report the no-op case,
which is the one worth noticing; stay quiet when the add was applied so this does not add noise
to every run. Defined-behaviour coverage for these intrinsics comes from the coarse-grained
(hipHostMallocNonCoherent) tests, which assert strictly.
*/
template <typename TestType>
inline void CheckFineGrainUnsafeAtomicAdd(TestType value, TestType returned, int initial,
                                          int increment, const std::string& gfxName) {
  const bool applied = (value == static_cast<TestType>(initial + increment)) &&
                       (returned == static_cast<TestType>(initial));
  const bool noOp = (value == static_cast<TestType>(initial)) && (returned == 0);

  if (noOp) {
    WARN("unsafeAtomicAdd on fine-grained memory was not applied (undefined behaviour) on "
         << gfxName << " -- value=" << value << " returned=" << returned);
  }
  INFO("fine-grained unsafe atomic add on " << gfxName << ": value=" << value
                                            << " returned=" << returned);
  REQUIRE((applied || noOp));
}
}  // namespace HipTest
