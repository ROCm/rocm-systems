/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "half_precision_common.hh"
#include "casting_common.hh"

/**
 * @addtogroup HalfPrecisionCastingIntTypes HalfPrecisionCastingIntTypes
 * @{
 * @ingroup MathTest
 */

#define CAST_HALF2INT_RN_TEST_DEF(kern_name, T)                                                    \
  CAST_KERNEL_DEF(kern_name, T, Float16)                                                           \
  CAST_F2I_RZ_REF_DEF(kern_name, T, Float16)                                                       \
                                                                                                   \
  HIP_TEST_CASE(Unit_Device_##kern_name##_Accuracy_Positive) {                                     \
    T (*ref)(Float16) = kern_name##_ref;                                                           \
    CastUnaryHalfPrecisionTest(kern_name##_kernel, ref, EqValidatorBuilderFactory<T>());           \
  }

// Rounds the __half value with ref_func, then saturates and converts it like the rz reference.
// Rounding is exact in half precision, so the result is converted back to Float16 unchanged.
#define CAST_HALF2INT_RND_REF_DEF(func_name, T, ref_func)                                          \
  T func_name##_ref(Float16 arg) {                                                                 \
    const Float16 rounded{ref_func(static_cast<float>(arg))};                                      \
    if (rounded >= static_cast<double>(std::numeric_limits<T>::max()))                             \
      return std::numeric_limits<T>::max();                                                        \
    else if (rounded <= static_cast<double>(std::numeric_limits<T>::min()))                        \
      return std::numeric_limits<T>::min();                                                        \
    return static_cast<T>(rounded);                                                                \
  }

#define CAST_HALF2INT_RND_TEST_DEF(kern_name, T, ref_func)                                         \
  CAST_KERNEL_DEF(kern_name, T, Float16)                                                           \
  CAST_HALF2INT_RND_REF_DEF(kern_name, T, ref_func)                                                \
                                                                                                   \
  HIP_TEST_CASE(Unit_Device_##kern_name##_Accuracy_Positive) {                                     \
    T (*ref)(Float16) = kern_name##_ref;                                                           \
    CastUnaryHalfPrecisionTest(kern_name##_kernel, ref, EqValidatorBuilderFactory<T>());           \
  }

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2int_rn` for all possible inputs. The results are compared against
 * reference function which rounds the __half value to the nearest even integer and
 * converts it to int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2int_rn, int, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2int_rz` for all possible inputs. The results are compared against
 * reference function which performs __half cast to int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2int_rz, int)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2int_rd` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward negative infinity and
 * converts it to int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2int_rd, int, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2int_ru` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward positive infinity and
 * converts it to int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2int_ru, int, std::ceil)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2uint_rn` for all possible inputs. The results are compared against
 * reference function which rounds the __half value to the nearest even integer and
 * converts it to unsigned int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2uint_rn, unsigned int, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2uint_rz` for all possible inputs. The results are compared against
 * reference function which performs __half cast to unsigned int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2uint_rz, unsigned int)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2uint_rd` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward negative infinity and
 * converts it to unsigned int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2uint_rd, unsigned int, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2uint_ru` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward positive infinity and
 * converts it to unsigned int.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2uint_ru, unsigned int, std::ceil)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2short_rn` for all possible inputs. The results are compared
 * against reference function which rounds the __half value to the nearest even integer and
 * converts it to short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2short_rn, short, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2short_rz` for all possible inputs. The results are compared
 * against reference function which performs __half cast to short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2short_rz, short)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2short_rd` for all possible inputs. The results are compared
 * against reference function which rounds the __half value toward negative infinity and
 * converts it to short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2short_rd, short, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2short_ru` for all possible inputs. The results are compared
 * against reference function which rounds the __half value toward positive infinity and
 * converts it to short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2short_ru, short, std::ceil)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ushort_rn` for all possible inputs. The results are compared
 * against reference function which rounds the __half value to the nearest even integer and
 * converts it to unsigned short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ushort_rn, unsigned short, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ushort_rz` for all possible inputs. The results are compared
 * against reference function which performs __half cast to unsigned short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2ushort_rz, unsigned short)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ushort_rd` for all possible inputs. The results are compared
 * against reference function which rounds the __half value toward negative infinity and
 * converts it to unsigned short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ushort_rd, unsigned short, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ushort_ru` for all possible inputs. The results are compared
 * against reference function which rounds the __half value toward positive infinity and
 * converts it to unsigned short.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ushort_ru, unsigned short, std::ceil)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ll_rn` for all possible inputs. The results are compared against
 * reference function which rounds the __half value to the nearest even integer and
 * converts it to long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ll_rn, long long, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ll_rz` for all possible inputs. The results are compared against
 * reference function which performs __half cast to long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2ll_rz, long long)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ll_rd` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward negative infinity and
 * converts it to long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ll_rd, long long, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ll_ru` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward positive infinity and
 * converts it to long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ll_ru, long long, std::ceil)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ull_rn` for all possible inputs. The results are compared against
 * reference function which rounds the __half value to the nearest even integer and
 * converts it to unsigned long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ull_rn, unsigned long long, std::rint)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ull_rz` for all possible inputs. The results are compared against
 * reference function which performs __half cast to unsigned long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RN_TEST_DEF(__half2ull_rz, unsigned long long)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ull_rd` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward negative infinity and
 * converts it to unsigned long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ull_rd, unsigned long long, std::floor)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half2ull_ru` for all possible inputs. The results are compared against
 * reference function which rounds the __half value toward positive infinity and
 * converts it to unsigned long long.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
CAST_HALF2INT_RND_TEST_DEF(__half2ull_ru, unsigned long long, std::ceil)

CAST_KERNEL_DEF(__half_as_short, short, Float16)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half_as_short` for all possible inputs. The results are compared
 * against reference function which performs copy of __half value to short variable.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_Device___half_as_short_Accuracy_Positive) {
  short (*ref)(Float16) = type2_as_type1_ref<short, Float16>;
  CastUnaryHalfPrecisionTest(__half_as_short_kernel, ref, EqValidatorBuilderFactory<short>());
}

CAST_KERNEL_DEF(__half_as_ushort, unsigned short, Float16)

/**
 * Test Description
 * ------------------------
 *    - Tests that checks `__half_as_ushort` for all possible inputs. The results are compared
 * against reference function which performs copy of __half value to unsigned short variable.
 *
 * Test source
 * ------------------------
 *    - unit/math/casting_half2int_funcs.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.2
 */
HIP_TEST_CASE(Unit_Device___half_as_ushort_Accuracy_Positive) {
  unsigned short (*ref)(Float16) = type2_as_type1_ref<unsigned short, Float16>;
  CastUnaryHalfPrecisionTest(__half_as_ushort_kernel, ref,
                             EqValidatorBuilderFactory<unsigned short>());
}

/**
 * End doxygen group MathTest.
 * @}
 */
