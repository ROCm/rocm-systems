/*************************************************************************
 * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "bitops.h"

#include <climits>
#include <cstdint>
#include <limits>

#include "gtest/gtest.h"

#include "nccl_device/utility.h"

namespace RcclUnitTesting
{

TEST(BitOpsHostHelpers, MinAndAlignment) {
    static_assert(minval(7, -2, 4, 0) == -2, "minimum remains constexpr");
    static_assert(alignDown(uint64_t{65}, uint64_t{16}) == 64, "alignment remains constexpr");
    EXPECT_EQ(minval(7), 7);
    EXPECT_EQ(minval(UINT64_MAX, uint64_t{1}, uint64_t{0}), 0);
    EXPECT_EQ(alignDown(UINT64_MAX, uint64_t{16}), UINT64_MAX - 15);
}

TEST(BitOpsHostHelpers, ReciprocalDivision) {
    const uint64_t divisors[] = {1, 2, 3, 7, 16, UINT32_MAX, uint64_t{1} << 32, UINT64_MAX};
    for (uint64_t divisor : divisors) {
        const uint64_t reciprocal = idivRcp64(divisor);
        const uint64_t numerators[] = {0, 1, divisor - 1, divisor, UINT64_MAX - 1, UINT64_MAX};
        for (uint64_t numerator : numerators) {
            uint64_t quotient = 0;
            uint64_t remainder = 0;
            idivmodFast64(&quotient, &remainder, numerator, divisor, reciprocal);
            EXPECT_EQ(quotient, numerator / divisor);
            EXPECT_EQ(remainder, numerator % divisor);
            EXPECT_EQ(idivFast64(numerator, divisor, reciprocal), static_cast<uint32_t>(numerator / divisor));
            EXPECT_EQ(imodFast64(numerator, divisor, reciprocal), numerator % divisor);
            if (divisor <= UINT32_MAX && numerator <= UINT32_MAX) {
                EXPECT_EQ(idivFast32(numerator, divisor, idivRcp32(divisor)), numerator / divisor);
            }
        }
    }
}

TEST(BitOpsHostHelpers, ReciprocalProducts) {
    const uint32_t factors[] = {1, 2, 3, 7, 16, 65535};
    for (uint32_t first : factors) {
        for (uint32_t second : factors) {
            EXPECT_EQ(imulRcp32(first, idivRcp32(first), second, idivRcp32(second)), idivRcp32(first * second));
            EXPECT_EQ(imulRcp64(first, idivRcp64(first), second, idivRcp64(second)),
                      idivRcp64(uint64_t{first} * second));
        }
    }
    EXPECT_EQ(mul64hi(UINT64_MAX, UINT64_MAX), UINT64_MAX - 1);
    EXPECT_EQ(mul64hi(uint64_t{1} << 63, 2), 1);
    EXPECT_EQ(mul64hi(0, UINT64_MAX), 0);
}

TEST(DIVUP, DIVUPSuccess) {
    EXPECT_EQ(DIVUP(0, 8), 0);
    EXPECT_EQ(DIVUP(1, 8), 1);
    EXPECT_EQ(DIVUP(7, 8), 1);
    EXPECT_EQ(DIVUP(8, 8), 1);
    EXPECT_EQ(DIVUP(9, 8), 2);
}

TEST(ROUNDUP, ROUNDUPSuccess) {
    EXPECT_EQ(ROUNDUP(0, 8), 0);
    EXPECT_EQ(ROUNDUP(1, 8), 8);
    EXPECT_EQ(ROUNDUP(7, 8), 8);
    EXPECT_EQ(ROUNDUP(8, 8), 8);
    EXPECT_EQ(ROUNDUP(9, 8), 16);
    EXPECT_EQ(ROUNDUP(15, 8), 16);
    EXPECT_EQ(ROUNDUP(16, 8), 16);
    EXPECT_EQ(ROUNDUP(17, 8), 24);
}

TEST(ALIGN_POWER, ALIGN_POWERSuccess) {
    EXPECT_EQ(ALIGN_POWER(7, 8), 8);
    EXPECT_EQ(ALIGN_POWER(8, 8), 8);
    EXPECT_EQ(ALIGN_POWER(9, 8), 16);
}

TEST(ALIGN_SIZE, ALIGN_SIZESuccess) {
    int alignSize = 1;
    ALIGN_SIZE(alignSize, 8);
    EXPECT_EQ(alignSize, 8);
    alignSize = 7;
    ALIGN_SIZE(alignSize, 8);
    EXPECT_EQ(alignSize, 8);
}

TEST(u32fp8MaxValue, u32fp8MaxValueSuccess) {
    EXPECT_EQ(u32fp8MaxValue(), 0xf0000000);
}

TEST(u32fp8Decode, u32fp8DecodeSuccess) {
    uint32_t u32Val{2};
    EXPECT_EQ(u32fp8Decode(u32Val), static_cast<uint8_t>(2));
}

TEST(u32fp8Encode, u32fp8EncodeSuccess) {
    uint8_t u8Val{2};
    EXPECT_EQ(u32fp8Encode(u8Val), static_cast<uint32_t>(2));
}

TEST(u32fpEncode, u32fpEncodeSuccess) {
    // log2x is 1, use bitsPerPow2 = 1
    uint32_t u32Val{0xFFFFFFFF}; // 32 bits set to 1
    uint32_t u32ExpectVal = 63;
    int bitsPerPow2 = 1;
    EXPECT_EQ(u32fpEncode(u32Val, bitsPerPow2), u32ExpectVal);
}

TEST(u32fpDecode, u32fpDecodeSuccess) {
    int bitsPerPow2 = 1;
    uint32_t u32Val = u32fpEncode(0xFFFFFFFF, bitsPerPow2); // encoded value (== 63)
    uint32_t u32ExpectVal = 0x40000000;
    EXPECT_EQ(u32fpDecode(u32Val, bitsPerPow2), u32ExpectVal);
}

TEST(getHash, getHashSuccess) {
    std::vector<uint32_t> u32Vec{2, 4, 8, 16, 32, 64, 128, 256};
    uint64_t expectedHash = 0xa4495d05731e3337;
    auto ret = getHash(u32Vec.data(), u32Vec.size() * sizeof(uint32_t));
    EXPECT_EQ(ret, expectedHash);

    std::vector<float> floatVec{2.0f};
    expectedHash = 0xedbaa57e84d6dbaa;
    ret = getHash(floatVec.data());
    EXPECT_EQ(ret, expectedHash);
}

TEST(eatHash, eatHashSuccess){
    uint64_t acc[2] = {0, 0};
    uint64_t expectedAcc[2] = {8617830242246783886ull, 2410367826245614052ull};
    std::vector<uint32_t> u32Vec{2, 4, 8, 16, 32, 64, 128, 256};
    eatHash(acc, u32Vec.data());
    EXPECT_EQ(acc[0], expectedAcc[0]);
    EXPECT_EQ(acc[1], expectedAcc[1]);
}

template <typename T>
class BitOpsTemplateAllIntTestsFixture : public testing::Test {
public:
    ~BitOpsTemplateAllIntTestsFixture() override = default;
protected:
    T valX_{};
    T valY_{};
    T valZ_{};
};

using BitOpsAllIntTypes = ::testing::Types<short, unsigned short, int, unsigned int, long, unsigned long, long long, unsigned long long>;

TYPED_TEST_SUITE(BitOpsTemplateAllIntTestsFixture, BitOpsAllIntTypes);

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, divUpSuccess) {
    this->valX_ = 0;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(divUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 1;
    this->valY_= 8;
    this->valZ_= 1;
    EXPECT_EQ(divUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 7;
    this->valY_= 8;
    this->valZ_= 1;
    EXPECT_EQ(divUp(this->valX_, this->valY_), this->valZ_);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, roundUpSuccess) {
    this->valX_ = 0;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(roundUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 1;
    this->valY_= 8;
    this->valZ_= 8;
    EXPECT_EQ(roundUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 7;
    this->valY_= 8;
    this->valZ_= 8;
    EXPECT_EQ(roundUp(this->valX_, this->valY_), this->valZ_);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, roundDownSuccess) {
    this->valX_ = 0;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(roundDown(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 1;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(roundDown(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 7;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(roundDown(this->valX_, this->valY_), this->valZ_);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, alignUpSuccess) {
    this->valX_ = 0;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(alignUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 1;
    this->valY_= 8;
    this->valZ_= 8;
    EXPECT_EQ(alignUp(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 7;
    this->valY_= 8;
    this->valZ_= 8;
    EXPECT_EQ(alignUp(this->valX_, this->valY_), this->valZ_);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, alignDownSuccess) {
    this->valX_ = 0;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(alignDown(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 1;
    this->valY_= 8;
    this->valZ_= 0;
    EXPECT_EQ(alignDown(this->valX_, this->valY_), this->valZ_);
    this->valX_ = 9;
    this->valY_= 8;
    this->valZ_= 8;
    EXPECT_EQ(alignDown(this->valX_, this->valY_), this->valZ_);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, BitOpsCountOneBitsSuccess) {
    this->valX_ = 3; // 0b11
    int expectedBitCount = 2; 
    EXPECT_EQ(countOneBits(this->valX_), expectedBitCount);
    EXPECT_EQ(countOneBits(TypeParam{0}), 0);
    EXPECT_EQ(countOneBits(std::numeric_limits<TypeParam>::max()), std::numeric_limits<TypeParam>::digits);
    const TypeParam highest = TypeParam{1} << (std::numeric_limits<TypeParam>::digits - 1);
    EXPECT_EQ(countOneBits(highest), 1);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, BitOpsFirstOneBitsSuccess) {
    this->valX_ = 3; // 0b11
    int expectedFirstOneBitIndex = 0; 
    EXPECT_EQ(firstOneBit(this->valX_), expectedFirstOneBitIndex);
    EXPECT_EQ(firstOneBit(TypeParam{0}), -1);
    const int highestBit = std::numeric_limits<TypeParam>::digits - 1;
    const TypeParam highest = TypeParam{1} << highestBit;
    EXPECT_EQ(firstOneBit(highest), highestBit);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, BitOpsPopFirstOneBitsSuccess) {
    this->valX_ = 3; // 0b11
    int expectedPopFirstOneBitIndex = 0; // 0b01
    EXPECT_EQ(popFirstOneBit(&(this->valX_)), expectedPopFirstOneBitIndex);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, log2DownSuccess) {
    this->valX_ = 0;
    EXPECT_EQ(log2Down(this->valX_), -1);
    this->valX_ = 1;
    EXPECT_EQ(log2Down(this->valX_), 0);
    this->valX_ = 2;
    EXPECT_EQ(log2Down(this->valX_), 1);
    for (int bit = 1; bit < std::numeric_limits<TypeParam>::digits; ++bit) {
        const TypeParam power = TypeParam{1} << bit;
        EXPECT_EQ(log2Down(static_cast<TypeParam>(power - 1)), bit - 1) << "bit=" << bit;
        EXPECT_EQ(log2Down(power), bit) << "bit=" << bit;
        EXPECT_EQ(log2Down(static_cast<TypeParam>(power + 1)), bit) << "bit=" << bit;
    }
}


TYPED_TEST(BitOpsTemplateAllIntTestsFixture, log2UpSuccess) {
    this->valX_ = 0;
    EXPECT_EQ(log2Up(this->valX_), 0);
    this->valX_ = 1;
    EXPECT_EQ(log2Up(this->valX_), 0);
    this->valX_ = 2;
    EXPECT_EQ(log2Up(this->valX_), 1);
    this->valX_ = 3;
    EXPECT_EQ(log2Up(this->valX_), 2);
    for (int bit = 1; bit < std::numeric_limits<TypeParam>::digits; ++bit) {
        const TypeParam power = TypeParam{1} << bit;
        EXPECT_EQ(log2Up(power), bit) << "bit=" << bit;
        EXPECT_EQ(log2Up(static_cast<TypeParam>(power + 1)), bit + 1) << "bit=" << bit;
    }
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, pow2UpSuccess){
    this->valX_ = 0;
    EXPECT_EQ(pow2Up(this->valX_), 1);
    this->valX_ = 1;
    EXPECT_EQ(pow2Up(this->valX_), 1);
    this->valX_ = 2;
    EXPECT_EQ(pow2Up(this->valX_), 2);
    this->valX_ = 3;
    EXPECT_EQ(pow2Up(this->valX_), 4);
}

TYPED_TEST(BitOpsTemplateAllIntTestsFixture, pow2DownSuccess){
    this->valX_ = 1;
    EXPECT_EQ(pow2Down(this->valX_), 1);
    this->valX_ = 2;
    EXPECT_EQ(pow2Down(this->valX_), 2);
    this->valX_ = 3;
    EXPECT_EQ(pow2Down(this->valX_), 2);
}

template <typename T>
class BitOpsTemplateUnsignedTestsFixture : public testing::Test {
public:
    ~BitOpsTemplateUnsignedTestsFixture() override = default;
protected:
    T reverseSubBits_{2};
    T reverseBits_{2};
};

using BitOpsUnsignedTypes = ::testing::Types<unsigned short, unsigned int, unsigned long, unsigned long long>;

TYPED_TEST_SUITE(BitOpsTemplateUnsignedTestsFixture, BitOpsUnsignedTypes);

TYPED_TEST(BitOpsTemplateUnsignedTestsFixture, reverseSubBitsSuccess) {
    auto ret = reverseSubBits<TypeParam, 1>(this->reverseSubBits_);
    EXPECT_EQ(ret, this->reverseSubBits_);
    constexpr int width = std::numeric_limits<TypeParam>::digits;
    EXPECT_EQ((reverseSubBits<TypeParam, width>(TypeParam{1})), TypeParam{1} << (width - 1));
    EXPECT_EQ((reverseSubBits<TypeParam, width>(TypeParam{1} << (width - 1))), TypeParam{1});
    ret = reverseSubBits<TypeParam, 2>(this->reverseSubBits_);
    EXPECT_EQ(ret, 1);
    ret = reverseSubBits<TypeParam, 4>(this->reverseSubBits_);
    EXPECT_EQ(ret, 4); 
    ret = reverseSubBits<TypeParam, 8>(this->reverseSubBits_);
    EXPECT_EQ(ret, 64); 
    ret = reverseSubBits<TypeParam, 16>(this->reverseSubBits_);
    EXPECT_EQ(ret, 16384);
    if(!std::is_same<TypeParam, unsigned short>::value) {
        ret = reverseSubBits<TypeParam, 32>(this->reverseSubBits_);
        EXPECT_EQ(ret, 1073741824);
    }
}

TYPED_TEST(BitOpsTemplateUnsignedTestsFixture, reverseBitsSuccess) {
    auto ret = reverseBits(this->reverseBits_, 2);
    EXPECT_EQ(ret, 1);
    ret = reverseBits(this->reverseBits_, 16);
    EXPECT_EQ(ret, 16384);
}

// One 4 GiB stride, the unit of add4G's delta.
constexpr uint64_t k4G = 1ULL << 32;

// add4G backs the LSA peer pointer math; always qualify, since bitops.h declares a same-signature ::add4G.
TEST(Add4G, AddsDeltaTimes4G) {
    constexpr uint64_t kBase = 0x00000002ABCDEF01ULL;
    EXPECT_EQ(nccl::utility::add4G(kBase, 0), kBase);
    EXPECT_EQ(nccl::utility::add4G(kBase, 1), kBase + k4G);
    EXPECT_EQ(nccl::utility::add4G(kBase, 3), kBase + 3 * k4G);
    EXPECT_EQ(nccl::utility::add4G(kBase, -1), kBase - k4G);
    EXPECT_EQ(nccl::utility::add4G(kBase, -2), kBase - 2 * k4G);
}

TEST(Add4G, LowWordUntouchedHighWordWraps) {
    EXPECT_EQ(nccl::utility::add4G(0x00000001FFFFFFFFULL, 1), 0x00000002FFFFFFFFULL);
    EXPECT_EQ(nccl::utility::add4G(0xFFFFFFFF00000005ULL, 1), 0x0000000000000005ULL);
    EXPECT_EQ(nccl::utility::add4G(0x0000000000000005ULL, -1), 0xFFFFFFFF00000005ULL);
    EXPECT_EQ(nccl::utility::add4G(0ULL, INT_MAX), 0x7FFFFFFF00000000ULL);
    EXPECT_EQ(nccl::utility::add4G(0ULL, INT_MIN), 0x8000000000000000ULL);
}

TEST(Add4G, PointerBase) {
    constexpr uintptr_t kAddr = 0x00007F0012345000ULL;
    constexpr int kStride4G = 2;
    constexpr int kNumRanks = 4;
    char* cbase = reinterpret_cast<char*>(kAddr);
    void* vbase = reinterpret_cast<void*>(kAddr);
    for (int rank = 0; rank < kNumRanks; ++rank) {
        const int delta4G = rank * kStride4G;
        const uintptr_t expected = kAddr + static_cast<uintptr_t>(delta4G) * k4G;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(nccl::utility::add4G(cbase, delta4G)), expected);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(nccl::utility::add4G(vbase, delta4G)), expected);
    }
    char* top = nccl::utility::add4G(cbase, 3 * kStride4G);
    EXPECT_EQ(nccl::utility::add4G(top, -3 * kStride4G), cbase);
}

}
