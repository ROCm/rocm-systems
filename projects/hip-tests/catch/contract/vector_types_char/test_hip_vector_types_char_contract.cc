/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

// Contract tests for the HIP charN vector types (char1-char4).
//
// HIP declares char1-char4 with signed char members to match CUDA, which
// declares charN with signed char members. These cases pin that element-type
// guarantee and the layout guarantees (size/alignment) that depend on it, plus
// — on AMD — the texture/surface channel-type traits that gate texture-object
// and surface fetches templated on charN.

#include <cstddef>
#include <type_traits>
#include <utility>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>

// char and signed char are distinct C++ types; charN members must be signed
// char on every backend (CUDA's charN are signed char, and HIP's AMD headers
// alias char1-char4 to HIP_vector_type<signed char, N>).
static_assert(std::is_same<decltype(char1{}.x), signed char>::value,
              "char1::x must be signed char");
static_assert(std::is_same<decltype(char2{}.x), signed char>::value &&
                  std::is_same<decltype(char2{}.y), signed char>::value,
              "char2 members must be signed char");
static_assert(std::is_same<decltype(char3{}.x), signed char>::value &&
                  std::is_same<decltype(char3{}.y), signed char>::value &&
                  std::is_same<decltype(char3{}.z), signed char>::value,
              "char3 members must be signed char");
static_assert(std::is_same<decltype(char4{}.x), signed char>::value &&
                  std::is_same<decltype(char4{}.y), signed char>::value &&
                  std::is_same<decltype(char4{}.z), signed char>::value &&
                  std::is_same<decltype(char4{}.w), signed char>::value,
              "char4 members must be signed char");

// The member type is observable through the address-of expression: &v.x must
// bind to a signed char pointer (this is the CUDA-compatibility breakage that
// motivated the change).
static_assert(
    std::is_same<decltype(&std::declval<char4&>().x), signed char*>::value,
    "&char4::x must be a signed char pointer");

// BACKEND-DIFF: __hip_is_tex_surf_*_channel_type and the AMD texture/surface
// fetch templates are AMD-only headers, so the trait instantiations below are
// compiled only on AMD. The type-identity guarantees above hold on both
// backends because CUDA's charN are also signed char.
#if HT_AMD
#include <hip/amd_detail/texture_fetch_functions.h>

// Texture-object and surface fetches are SFINAE-gated on these traits, so a
// charN element type must be accepted alongside char and unsigned char.
static_assert(__hip_is_tex_surf_scalar_channel_type<signed char>::value,
              "signed char must be a scalar texture/surface channel type");
static_assert(__hip_is_tex_surf_channel_type<char1>::value &&
                  __hip_is_tex_surf_channel_type<char2>::value &&
                  __hip_is_tex_surf_channel_type<char4>::value,
              "char1/char2/char4 must be texture/surface channel types");
static_assert(!__hip_is_tex_surf_channel_type<char3>::value,
              "rank-3 vectors are not texture/surface channel types");
static_assert(__hip_is_tex_normalized_channel_type<signed char>::value &&
                  __hip_is_tex_normalized_channel_type<char1>::value &&
                  __hip_is_tex_normalized_channel_type<char2>::value &&
                  __hip_is_tex_normalized_channel_type<char4>::value,
              "charN must be normalized texture/surface channel types");
#endif  // HT_AMD

// char1-char4 keep the CUDA layout: 1/2/4 bytes, aligned to 1/2/4 bytes.
// @asserts: char1-char4 - member type is signed char and the CUDA layout (size/alignment) is preserved
HIP_TEST_CASE(Contract_VectorTypesChar_HipCharVectorTypes_SignedCharMembers_PreserveLayout) {
  // Element type is signed char, verifiable at runtime as well as compile time.
  REQUIRE(std::is_same<decltype(char1{}.x), signed char>::value);
  REQUIRE(std::is_same<decltype(char4{}.x), signed char>::value);
  REQUIRE(std::is_same<decltype(char4{}.w), signed char>::value);

  // &v.x binds to signed char* (the CUDA-compatibility guarantee).
  char4 v{};
  signed char* p = &v.x;
  *p = static_cast<signed char>(-128);
  REQUIRE(v.x == static_cast<signed char>(-128));

  // Sizes and alignments match CUDA's charN layout.
  REQUIRE(sizeof(char1) == 1);
  REQUIRE(sizeof(char2) == 2);
  REQUIRE(sizeof(char3) == 3);
  REQUIRE(sizeof(char4) == 4);
  REQUIRE(alignof(char1) == 1);
  REQUIRE(alignof(char2) == 2);
  REQUIRE(alignof(char3) == 1);  // CUDA char3 is 1-byte aligned
  REQUIRE(alignof(char4) == 4);

  // make_charN factories produce the expected values (they already took
  // signed char arguments before the change and must keep doing so).
  const char1 c1 = make_char1(static_cast<signed char>(1));
  const char2 c2 = make_char2(static_cast<signed char>(2), static_cast<signed char>(3));
  const char4 c4 =
      make_char4(static_cast<signed char>(4), static_cast<signed char>(5),
                 static_cast<signed char>(6), static_cast<signed char>(7));
  REQUIRE(c1.x == 1);
  REQUIRE(c2.x == 2);
  REQUIRE(c2.y == 3);
  REQUIRE(c4.x == 4);
  REQUIRE(c4.y == 5);
  REQUIRE(c4.z == 6);
  REQUIRE(c4.w == 7);
}
