#include "DeviceTestBase.hpp"

#include <cstdint>
#include <vector>

#include "device.h"
#include "op128.h"
#include "reduce_kernel.h"

namespace RcclUnitTesting {
namespace {

static_assert(!RedOpArg<FuncSum<float>>::ArgUsed, "sum has no indirect scalar");
static_assert(!RedOpArg<FuncMinMax<float>>::ArgUsed, "min/max uses an immediate argument");
static_assert(!RedOpArg<FuncSumPostDiv<uint64_t>>::ArgUsed, "average uses an immediate argument");
static_assert(RedOpArg<FuncPreMulSum<float>>::ArgUsed, "pre-multiply supports a device scalar");
static_assert(RedOpArg<FuncPreMulSum<rccl_float8>>::ArgUsed, "fp8 supports a device scalar");
static_assert(RedOpArg<FuncPreMulSum<rccl_bfloat8>>::ArgUsed, "bf8 supports a device scalar");

__global__ void divideUint64(const uint64_t* numerators, const uint64_t* denominators,
                             uint64_t* results, size_t count) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) results[index] = Divider<uint64_t>::divide(numerators[index], denominators[index]);
}

class ReductionArgsTest : public DeviceTestBase {};

TEST_F(ReductionArgsTest, Uint64DivisionBoundaries) {
  const uint64_t values[] = {0, 1, 2, 3, 7, UINT32_MAX, uint64_t{1} << 32,
                             uint64_t{1} << 63, UINT64_MAX - 1, UINT64_MAX};
  std::vector<uint64_t> numerators;
  std::vector<uint64_t> denominators;
  std::vector<uint64_t> expected;
  for (uint64_t numerator : values) {
    for (uint64_t denominator : values) {
      numerators.push_back(numerator);
      denominators.push_back(denominator);
      expected.push_back(denominator == 0 ? UINT64_MAX : numerator / denominator);
    }
  }
  DeviceBuffer<uint64_t> deviceNumerators(numerators.size());
  DeviceBuffer<uint64_t> deviceDenominators(denominators.size());
  DeviceBuffer<uint64_t> deviceResults(expected.size());
  deviceNumerators.copyFrom(numerators);
  deviceDenominators.copyFrom(denominators);
  divideUint64<<<1, 128>>>(deviceNumerators.ptr, deviceDenominators.ptr, deviceResults.ptr, expected.size());
  syncAndCheck();
  const auto results = deviceResults.copyTo();
  ASSERT_EQ(results.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(results[index], expected[index]) << numerators[index] << " / " << denominators[index];
  }
}

}
}
