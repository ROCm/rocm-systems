////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

// Generally useful utility functions

#ifndef HSA_RUNTIME_CORE_UTIL_UTILS_H_
#define HSA_RUNTIME_CORE_UTIL_UTILS_H_

#include "stdint.h"
#include "stddef.h"
#include "stdlib.h"
#include "stdarg.h"
#include "string.h"
#if defined(__linux__) || defined(__FreeBSD__)
#include "unistd.h"
#endif
#include <assert.h>
#include <iostream>
#include <string>
#include <algorithm>
#include <sstream>
#include <thread>
#include <locale>

#ifndef __has_builtin
#define __has_builtin(x) 0
#endif

#if defined(__GNUC__)
#if defined(__i386__) || defined(__x86_64__)
#include <x86intrin.h>
#elif defined(__powerpc64__) || defined(__PPC64__)
// PowerPC compatibility shim for x86 intrinsics
#define NO_WARN_X86_INTRINSICS
#include <x86intrin.h>
#endif
#endif
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include "intrin.h"
#endif

#include "core/util/logging.h"

namespace rocr {

typedef unsigned int uint;
typedef uint64_t uint64;

// 2MB huge page size
#define GPU_HUGE_PAGE_SIZE (2 << 20)

// 4KB page size
#define DEFAULT_GPU_PAGE_SIZE (1 << 12)


#if defined(__GNUC__)
#define __forceinline __inline__ __attribute__((always_inline))
#define __declspec(x) __attribute__((x))
#undef __stdcall
#define __stdcall  // __attribute__((__stdcall__))
#define __ALIGNED__(x) __attribute__((aligned(x)))

static __forceinline void* _aligned_malloc(size_t size, size_t alignment) {
#ifdef _ISOC11_SOURCE
  return aligned_alloc(alignment, size);
#else
  void *mem = NULL;
  if (0 != posix_memalign(&mem, alignment, size)) return NULL;
  return mem;
#endif
}
static __forceinline void _aligned_free(void* ptr) { return free(ptr); }
#elif defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#define __ALIGNED__(x) __declspec(align(x))
#if (_MSC_VER < 1800)  // < VS 2013
static __forceinline unsigned long long int strtoull(const char* str,
                                                     char** endptr, int base) {
  return static_cast<unsigned long long>(_strtoui64(str, endptr, base));
}
#endif
#if (_MSC_VER < 1900)  // < VS 2015
#define thread_local __declspec(thread)
#endif
#else
#error "Compiler and/or processor not identified."
#endif

#define STRING2(x) #x
#define STRING(x) STRING2(x)

#define PASTE2(x, y) x##y
#define PASTE(x, y) PASTE2(x, y)

#ifdef NDEBUG
#define debug_warning_n(exp, limit)                                                                \
  do {                                                                                             \
  } while (false)
#else
#if defined(__linux__) || defined(__FreeBSD__)
#define debug_warning_n(exp, limit)                                                                \
  do {                                                                                             \
    static std::atomic<unsigned int> count(0);                                                              \
    if (!(exp) && (limit == 0 || count < limit)) {                                                 \
      fprintf(stderr, "Warning: " STRING(exp) " in %s, " __FILE__ ":" STRING(__LINE__) "\n",       \
              __PRETTY_FUNCTION__);                                                                \
      count++;                                                                                     \
    }                                                                                              \
  } while (false)
#else
#define debug_warning_n(exp, limit)                                                                \
  do {                                                                                             \
    static std::atomic<int> count(0);                                                              \
    if (!(exp) && (limit == 0 || count < limit)) {                                                 \
      fprintf(stderr, "Warning: " STRING(exp) " in %s, " __FILE__ ":" STRING(__LINE__) "\n",       \
              __FUNCSIG__);                                                                        \
      count++;                                                                                     \
    }                                                                                              \
  } while (false)

#endif
#endif
#define debug_warning(exp) debug_warning_n((exp), 0)

#ifdef NDEBUG
#define debug_print(fmt, ...)                                                                      \
  do {                                                                                             \
  } while (false)
#else
#define debug_print(fmt, ...)                                                                      \
  do {                                                                                             \
    fprintf(stderr, fmt, ##__VA_ARGS__);                                                           \
  } while (false)
#endif

#ifdef NDEBUG
#define debug_print_n(fmt, ...)                                                                      \
  do {                                                                                             \
  } while (false)
#else
#define debug_print_n(limit, fmt, ...)                                                             \
  do {                                                                                             \
    static std::atomic<unsigned int> count(0);                                                              \
    if (limit == 0 || count < limit) {                                                             \
      fprintf(stderr, fmt, ##__VA_ARGS__);                                                         \
    count++;                                                                                       \
  }                                                                                                \
} while (false)
#endif

/* Limited printing when in release mode, always prints when in debug mode */
#ifdef NDEBUG
#define log_warning_n(limit, fmt, ...)                                                             \
  do {                                                                                             \
    static std::atomic<unsigned int> count(0);                                                     \
    if (limit == 0 || count < limit) {                                                             \
      fprintf(stderr, "Warning: " fmt, ##__VA_ARGS__);                                           \
      count++;                                                                                     \
    }                                                                                              \
  } while (false)
#else
#define log_warning_n(limit, fmt, ...)                                                             \
  do {                                                                                             \
    fprintf(stderr, "Warning: " fmt, ##__VA_ARGS__);                                             \
  } while (false)
#endif

#ifdef NDEBUG
#define ifdebug if (false)
#else
#define ifdebug if (true)
#endif

#define __FILENAME__ (strrchr(__FILE__, '/') ? strrchr(__FILE__, '/') + 1 : __FILE__)

// Legacy LogPrint macro - redirects to new logging system
// Maps legacy flags to new Log categories.
// Emits at DEBUG, not INFO: every legacy caller is a per-packet AQL or SDMA
// dump, and HSA_LOG_LEVEL=3 is documented as general operational info.
#define LogPrint(flag, format, ...)                                                                \
  do {                                                                                             \
    uint64_t _mask = 0;                                                                            \
    switch (flag) {                                                                                \
      case HSA_AMD_LOG_FLAG_AQL:                                                                   \
        _mask = rocr::LOG_INFO_CAT;                                                                \
        break;                                                                                     \
      case HSA_AMD_LOG_FLAG_SDMA:                                                                  \
        _mask = rocr::LOG_INFO_CAT;                                                                \
        break;                                                                                     \
      case HSA_AMD_LOG_FLAG_INFO:                                                                  \
        _mask = rocr::LOG_INFO_CAT;                                                                \
        break;                                                                                     \
      case HSA_AMD_LOG_FLAG_MEM:                                                                   \
        _mask = rocr::LOG_MEM;                                                                     \
        break;                                                                                     \
      case HSA_AMD_LOG_FLAG_ERROR:                                                                 \
        _mask = rocr::LOG_ERROR_CAT;                                                               \
        break;                                                                                     \
      default:                                                                                     \
        _mask = rocr::LOG_INFO_CAT;                                                                \
        break;                                                                                     \
    }                                                                                              \
    LogDebug(_mask, format, ##__VA_ARGS__);                                                        \
  } while (false)

// A macro to remove unused variable warnings
#define UNUSED(x) (void)(x)

// A macro to disallow the copy and move constructor and operator= functions
#define DISALLOW_COPY_AND_ASSIGN(TypeName)                                                         \
  TypeName(const TypeName&) = delete;                                                              \
  TypeName(TypeName&&) = delete;                                                                   \
  void operator=(const TypeName&) = delete;                                                        \
  void operator=(TypeName&&) = delete;

template <typename lambda>
class ScopeGuard {
 public:
  explicit __forceinline ScopeGuard(const lambda& release)
      : release_(release), dismiss_(false) {}

  ScopeGuard(ScopeGuard& rhs) { *this = rhs; }

  __forceinline ~ScopeGuard() noexcept(false) {
    if (!dismiss_) release_();
  }
  __forceinline ScopeGuard& operator=(ScopeGuard& rhs) {
    dismiss_ = rhs.dismiss_;
    release_ = rhs.release_;
    rhs.dismiss_ = true;
    return *this;
  }
  __forceinline void Dismiss() { dismiss_ = true; }

 private:
  lambda release_;
  bool dismiss_;
};

template <typename lambda>
static __forceinline ScopeGuard<lambda> MakeScopeGuard(lambda rel) {
  return ScopeGuard<lambda>(rel);
}

#define MAKE_SCOPE_GUARD_HELPER(lname, sname, ...) \
  auto lname = __VA_ARGS__;                        \
  ScopeGuard<decltype(lname)> sname(lname);
#define MAKE_SCOPE_GUARD(...)                                   \
  MAKE_SCOPE_GUARD_HELPER(PASTE(scopeGuardLambda, __COUNTER__), \
                          PASTE(scopeGuard, __COUNTER__), __VA_ARGS__)
#define MAKE_NAMED_SCOPE_GUARD(name, ...)                             \
  MAKE_SCOPE_GUARD_HELPER(PASTE(scopeGuardLambda, __COUNTER__), name, \
                          __VA_ARGS__)

/// @brief: Finds out the min one of two inputs, input must support ">"
/// operator.
/// @param: a(Input), a reference to type T.
/// @param: b(Input), a reference to type T.
/// @return: T.
template <class T>
static __forceinline T Min(const T& a, const T& b) {
  return (a > b) ? b : a;
}

template <class T, class... Arg>
static __forceinline T Min(const T& a, const T& b, Arg... args) {
  return Min(a, Min(b, args...));
}

/// @brief: Find out the max one of two inputs, input must support ">" operator.
/// @param: a(Input), a reference to type T.
/// @param: b(Input), a reference to type T.
/// @return: T.
template <class T>
static __forceinline T Max(const T& a, const T& b) {
  return (b > a) ? b : a;
}

template <class T, class... Arg>
static __forceinline T Max(const T& a, const T& b, Arg... args) {
  return Max(a, Max(b, args...));
}

/// @brief: Free the memory space which is newed previously.
/// @param: ptr(Input), a pointer to memory space. Can't be NULL.
/// @return: void.
struct DeleteObject {
  template <typename T>
  void operator()(const T* ptr) const {
    delete ptr;
  }
};

/// @brief: Checks if a value is power of two, if it is, return true. Be careful
/// when passing 0.
/// @param: val(Input), the data to be checked.
/// @return: bool.
template <typename T>
static __forceinline bool IsPowerOfTwo(T val) {
  return (val & (val - 1)) == 0;
}

/// @brief: Calculates the floor value aligned based on parameter of alignment.
/// If value is at the boundary of alignment, it is unchanged.
/// @param: value(Input), value to be calculated.
/// @param: alignment(Input), alignment value.
/// @return: T.
template <typename T>
static __forceinline T AlignDown(T value, size_t alignment) {
  return (T)((value / alignment) * alignment);
}

/// @brief: Same as previous one, but first parameter becomes pointer, for more
/// info, see the previous desciption.
/// @param: value(Input), pointer to type T.
/// @param: alignment(Input), alignment value.
/// @return: T*, pointer to type T.
template <typename T>
static __forceinline T* AlignDown(T* value, size_t alignment) {
  return (T*)AlignDown((intptr_t)value, alignment);
}

/// @brief: Calculates the ceiling value aligned based on parameter of
/// alignment.
/// If value is at the boundary of alignment, it is unchanged.
/// @param: value(Input), value to be calculated.
/// @param: alignment(Input), alignment value.
/// @param: T.
template <typename T>
static __forceinline T AlignUp(T value, size_t alignment) {
  return AlignDown((T)(value + alignment - 1), alignment);
}

/// @brief: Same as previous one, but first parameter becomes pointer, for more
/// info, see the previous desciption.
/// @param: value(Input), pointer to type T.
/// @param: alignment(Input), alignment value.
/// @return: T*, pointer to type T.
template <typename T>
static __forceinline T* AlignUp(T* value, size_t alignment) {
  return (T*)AlignDown((intptr_t)((uint8_t*)value + alignment - 1), alignment);
}

/// @brief: Checks if the input value is at the boundary of alignment, if it is,
/// @return true.
/// @param: value(Input), value to be checked.
/// @param: alignment(Input), alignment value.
/// @return: bool.
template <typename T>
static __forceinline bool IsMultipleOf(T value, size_t alignment) {
  return (AlignUp(value, alignment) == value);
}

/// @brief: Same as previous one, but first parameter becomes pointer, for more
/// info, see the previous desciption.
/// @param: value(Input), pointer to type T.
/// @param: alignment(Input), alignment value.
/// @return: bool.
template <typename T>
static __forceinline bool IsMultipleOf(T* value, size_t alignment) {
  return (AlignUp(value, alignment) == value);
}

static __forceinline uint32_t NextPow2(uint32_t value) {
  if (value == 0) return 1;
  uint32_t v = value - 1;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1;
}

static __forceinline uint64_t NextPow2(uint64_t value) {
  if (value == 0) return 1;
  uint64_t v = value - 1;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v |= v >> 32;
  return v + 1;
}

static __forceinline bool strIsEmpty(const char* str) noexcept { return str[0] == '\0'; }

static __forceinline std::string& ltrim(std::string& s) {
  auto it = std::find_if(s.begin(), s.end(),
                         [](char c) { return !std::isspace<char>(c, std::locale::classic()); });
  s.erase(s.begin(), it);
  return s;
}

static __forceinline std::string& rtrim(std::string& s) {
  auto it = std::find_if(s.rbegin(), s.rend(),
                         [](char c) { return !std::isspace<char>(c, std::locale::classic()); });
  s.erase(it.base(), s.end());
  return s;
}

static __forceinline std::string& trim(std::string& s) { return ltrim(rtrim(s)); }

static __forceinline void cpu_relax() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__) || defined(__powerpc64__)
  _mm_pause();
#elif __has_builtin(__builtin_arm_yield)
  __builtin_arm_yield();
#elif __has_builtin(__builtin_riscv_pause)
  __builtin_riscv_pause();
#elif __has_builtin(__loongarch_lp64)
// No cpu_relax() implementation for LoongArch64
#else
#warning "No cpu_relax() implementation for this processor"
#endif
}

static __forceinline void store_fence() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__) || defined(__powerpc64__)
  _mm_sfence();
#elif __has_builtin(__builtin_arm_dmb)
  __builtin_arm_dmb(0x2);  // oshst
#elif defined(__loongarch_lp64)
// sfence->wmb->c_wsync->c_w_w
// LoongArch barrier:  c_w_w completion previous(W) succeeding(W)
  __asm__ __volatile__ ("dbar 0" ::: "memory");
#elif defined(__riscv)
  __asm__ __volatile__("fence ow, ow" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static __forceinline void memory_fence() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__) || defined(__powerpc64__)
  _mm_mfence();
#elif __has_builtin(__builtin_arm_dsb)
  __builtin_arm_dsb(0xf);  // sy
#elif defined(__loongarch_lp64)
// full barrier-mb
  __asm__ __volatile__ ("dbar 0" ::: "memory");
#elif defined(__riscv)
  __asm__ __volatile__("fence iorw, iorw" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

/// @brief: Copies @p size bytes, a multiple of 16, to the 16-byte aligned @p dst without
/// allocating its lines in the CPU cache. Ordered only by a later store_fence().
static __forceinline void nontemporal_copy(void* dst, const void* src, size_t size) {
  assert((reinterpret_cast<uintptr_t>(dst) & 15) == 0 && (size & 15) == 0 &&
         "nontemporal_copy needs a 16-byte aligned dst and a multiple of 16 bytes");
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__) || defined(__powerpc64__)
  auto* dst_chunks = static_cast<__m128i*>(dst);
  auto* src_chunks = static_cast<const __m128i*>(src);
  for (size_t chunk_idx = 0; chunk_idx < size / sizeof(__m128i); ++chunk_idx)
    _mm_stream_si128(&dst_chunks[chunk_idx], _mm_loadu_si128(&src_chunks[chunk_idx]));
#else
  memcpy(dst, src, size);
#endif
}

static __forceinline void cacheline_flush(const void* p) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__) || defined(__powerpc64__)
  _mm_clflush(p);
#elif defined(__aarch64__) && (defined(__linux__) || defined(__FreeBSD__))
  __asm__ __volatile__("dc civac, %0" ::"r"(p) : "memory");
#elif defined(__loongarch_lp64)
// full barrier-mb
  __asm__ __volatile__ ("dbar 0" ::: "memory");
#else
#warning "No cacheline_flush() implementation for this processor"
  (void)p;
#endif
}

/// @brief: Evicts the cache line holding @p p from the CPU caches without waiting for it:
/// CLFLUSHOPT where @p clflushopt says the CPU has it, which later loads and stores don't wait
/// for, else CLFLUSH.
static __forceinline void cacheline_evict(const void* p, bool clflushopt) {
#if defined(_MSC_VER)
  if (clflushopt)
    _mm_clflushopt(const_cast<void*>(p));
  else
    _mm_clflush(p);
#elif defined(__x86_64__) || defined(__i386__)
  if (clflushopt) {
    auto* line = static_cast<volatile char*>(const_cast<void*>(p));
    __asm__ __volatile__("clflushopt %0" : "+m"(*line));
  } else {
    _mm_clflush(p);
  }
#else
  (void)clflushopt;
  cacheline_flush(p);
#endif
}

/// @brief: Flush the cachelines associated with the
/// provided address, offset, and length
/// @param: base(Input), base address to flush
/// @param: offset(Input), offset of base address to flush
/// @param: len(Input), length of buffer to flush
inline void FlushCpuCache(const void* base, size_t offset, size_t len) {
  // The loop below is a do-while: an empty range would still flush one cacheline.
  if (len == 0) return;

  static long cacheline_size = 0;

  if (!cacheline_size) {
    long sz = 64;
#if defined(__linux__)
  #ifdef _SC_LEVEL1_DCACHE_LINESIZE
		sz = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
  #else
		sz = 0;
#endif
#else
    //@todo abstract GetLogicalProcessorInformation call
#endif
    if (sz <= 0) return;
    cacheline_size = sz;
  }

  const char* cur = (const char*)base;
  cur += offset;
  uintptr_t lastline = (uintptr_t)(cur + len - 1) | (cacheline_size - 1);
  do {
    cacheline_flush(cur);
    cur += cacheline_size;
  } while (cur <= (const char*)lastline);
}

}  // namespace rocr

template <uint32_t lowBit, uint32_t highBit, typename T>
static __forceinline uint32_t BitSelect(T p) {
  static_assert(sizeof(T) <= sizeof(uintptr_t), "Type out of range.");
  static_assert(highBit < sizeof(uintptr_t) * 8, "Bit index out of range.");

  uintptr_t ptr = p;
  if (highBit != (sizeof(uintptr_t) * 8 - 1))
    return (uint32_t)((ptr & ((1ull << (highBit + 1)) - 1)) >> lowBit);
  else
    return (uint32_t)(ptr >> lowBit);
}

inline uint32_t PtrLow16Shift8(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  return (uint32_t)((ptr & 0xFFFFULL) >> 8);
}

inline uint32_t PtrHigh64Shift16(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  return (uint32_t)((ptr & 0xFFFFFFFFFFFF0000ULL) >> 16);
}

inline uint32_t PtrLow40Shift8(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  return (uint32_t)((ptr & 0xFFFFFFFFFFULL) >> 8);
}

inline uint32_t PtrHigh64Shift40(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  return (uint32_t)((ptr & 0xFFFFFF0000000000ULL) >> 40);
}

static inline uint8_t Ptr48High8(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  return (uint8_t)((ptr & 0xFF0000000000ULL) >> 40);
}

static inline uint32_t Ptr48Low32(const void* p) {
  uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
  assert((ptr & 0xFFFFFFFFFF00ULL) == ptr);
  return (uint32_t)((ptr & 0xFFFFFFFFFFULL) >> 8);
}

inline uint32_t PtrLow32(const void* p) {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
}

inline uint32_t PtrHigh32(const void* p) {
  uint32_t ptr = 0;
#ifdef HSA_LARGE_MODEL
  ptr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) >> 32);
#endif
  return ptr;
}

inline uint32_t HighPart(uint64_t value) { return (value & 0xFFFFFFFF00000000) >> 32; }

inline uint32_t LowPart(uint64_t value) { return (value & 0x00000000FFFFFFFF); }

/// @brief: Concatenates two numbers of type InType to a number of type OutType
/// @param: hi(Input), To be placed in the upper bits of the output
/// @param: lo(Input), To be placed in the lower bits of the output
/// @return: OutType, Concatenation of hi and lo
template <typename OutType, typename InType>
constexpr
    typename std::enable_if<std::is_integral<OutType>::value && std::is_integral<InType>::value &&
                                sizeof(OutType) >= 2 * sizeof(InType),
                            OutType>::type
    Concat(InType hi, InType lo) {
  OutType res = ((static_cast<OutType>(hi) << sizeof(InType) * 8) | static_cast<OutType>(lo));
  return res;
}


#include "atomic_helpers.h"

#endif  // HSA_RUNTIME_CORE_UTIL_UTILS_H_
