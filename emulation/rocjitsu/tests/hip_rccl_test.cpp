// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hip_rccl_test.cpp
/// @brief Minimal RCCL all-reduce smoke test for rocjitsu process-grid launch.

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_rank = 0;
int g_world_size = 2;
std::filesystem::path g_shared_dir;
int g_payload_elements = 16;

int parse_int(std::string_view text, std::string_view flag) {
  int value = 0;
  const auto *begin = text.data();
  const auto *end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) {
    throw std::runtime_error(std::string(flag) + " expects an integer");
  }
  return value;
}

bool consume_prefix(std::string_view arg, std::string_view prefix, std::string_view &value) {
  if (!arg.starts_with(prefix)) {
    return false;
  }
  value = arg.substr(prefix.size());
  return true;
}

void parse_arguments(int *argc, char **argv) {
  int write = 1;
  for (int read = 1; read < *argc; ++read) {
    std::string_view arg(argv[read]);
    std::string_view value;
    if (consume_prefix(arg, "--rank=", value)) {
      g_rank = parse_int(value, "--rank");
    } else if (consume_prefix(arg, "--world-size=", value)) {
      g_world_size = parse_int(value, "--world-size");
    } else if (consume_prefix(arg, "--shared-dir=", value)) {
      g_shared_dir = std::string(value);
    } else if (consume_prefix(arg, "--payload-elements=", value)) {
      g_payload_elements = parse_int(value, "--payload-elements");
    } else {
      argv[write++] = argv[read];
    }
  }
  *argc = write;

  if (g_world_size <= 0) {
    throw std::runtime_error("--world-size must be positive");
  }
  if (g_rank < 0 || g_rank >= g_world_size) {
    throw std::runtime_error("--rank must be in [0, world-size)");
  }
  if (g_shared_dir.empty()) {
    throw std::runtime_error("--shared-dir is required");
  }
  if (g_payload_elements <= 0) {
    throw std::runtime_error("--payload-elements must be positive");
  }
}

void write_file(const std::filesystem::path &path, const void *data, size_t size) {
  const auto tmp = path.string() + ".tmp." + std::to_string(::getpid());
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("failed to open " + tmp);
    }
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    if (!out) {
      throw std::runtime_error("failed to write " + tmp);
    }
  }
  std::filesystem::rename(tmp, path);
}

std::vector<char> read_file(const std::filesystem::path &path, size_t expected_size) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  std::vector<char> data(expected_size);
  in.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (in.gcount() != static_cast<std::streamsize>(data.size())) {
    return {};
  }
  char extra = 0;
  if (in.read(&extra, 1)) {
    return {};
  }
  return data;
}

ncclUniqueId exchange_unique_id() {
  std::filesystem::create_directories(g_shared_dir);
  const auto path = g_shared_dir / "nccl_unique_id.bin";
  ncclUniqueId id{};
  if (g_rank == 0) {
    const ncclResult_t result = ncclGetUniqueId(&id);
    if (result != ncclSuccess) {
      throw std::runtime_error(std::string("ncclGetUniqueId failed: ") +
                               ncclGetErrorString(result));
    }
    write_file(path, &id, sizeof(id));
    return id;
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    auto bytes = read_file(path, sizeof(id));
    if (bytes.size() == sizeof(id)) {
      std::memcpy(&id, bytes.data(), sizeof(id));
      return id;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  throw std::runtime_error("timed out waiting for RCCL unique ID");
}

class HipBuffer {
public:
  explicit HipBuffer(size_t bytes) {
    if (const hipError_t error = hipMalloc(&ptr_, bytes); error != hipSuccess) {
      throw std::runtime_error(std::string("hipMalloc failed: ") + hipGetErrorString(error));
    }
  }
  ~HipBuffer() {
    if (ptr_ != nullptr) {
      (void)hipFree(ptr_);
    }
  }
  HipBuffer(const HipBuffer &) = delete;
  HipBuffer &operator=(const HipBuffer &) = delete;
  void *get() const { return ptr_; }

private:
  void *ptr_ = nullptr;
};

class HipStream {
public:
  HipStream() {
    if (const hipError_t error = hipStreamCreate(&stream_); error != hipSuccess) {
      throw std::runtime_error(std::string("hipStreamCreate failed: ") + hipGetErrorString(error));
    }
  }
  ~HipStream() {
    if (stream_ != nullptr) {
      (void)hipStreamDestroy(stream_);
    }
  }
  HipStream(const HipStream &) = delete;
  HipStream &operator=(const HipStream &) = delete;
  hipStream_t get() const { return stream_; }

private:
  hipStream_t stream_ = nullptr;
};

class NcclComm {
public:
  NcclComm(int world_size, ncclUniqueId id, int rank) {
    if (const ncclResult_t result = ncclCommInitRank(&comm_, world_size, id, rank);
        result != ncclSuccess) {
      throw std::runtime_error(std::string("ncclCommInitRank failed: ") +
                               ncclGetErrorString(result));
    }
  }
  ~NcclComm() {
    if (comm_ != nullptr) {
      (void)ncclCommDestroy(comm_);
    }
  }
  NcclComm(const NcclComm &) = delete;
  NcclComm &operator=(const NcclComm &) = delete;
  ncclComm_t get() const { return comm_; }

private:
  ncclComm_t comm_ = nullptr;
};

} // namespace

TEST(RcclTest, AllReduce) {
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  ncclUniqueId id{};
  ASSERT_NO_THROW(id = exchange_unique_id());

  const size_t count = static_cast<size_t>(g_payload_elements);
  std::vector<float> input(count);
  std::vector<float> expected(count, 0.0f);
  for (size_t i = 0; i < count; ++i) {
    input[i] = static_cast<float>((g_rank + 1) * static_cast<int>(i + 1));
    for (int rank = 0; rank < g_world_size; ++rank) {
      expected[i] += static_cast<float>((rank + 1) * static_cast<int>(i + 1));
    }
  }

  HipBuffer send(count * sizeof(float));
  HipBuffer recv(count * sizeof(float));
  HipStream stream;
  NcclComm comm(g_world_size, id, g_rank);

  ASSERT_EQ(hipMemcpy(send.get(), input.data(), count * sizeof(float), hipMemcpyHostToDevice),
            hipSuccess);
  const ncclResult_t reduce =
      ncclAllReduce(send.get(), recv.get(), count, ncclFloat, ncclSum, comm.get(), stream.get());
  ASSERT_EQ(reduce, ncclSuccess) << ncclGetErrorString(reduce);
  ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

  std::vector<float> output(count);
  ASSERT_EQ(hipMemcpy(output.data(), recv.get(), count * sizeof(float), hipMemcpyDeviceToHost),
            hipSuccess);
  for (size_t i = 0; i < count; ++i) {
    EXPECT_NEAR(output[i], expected[i], std::max(1e-4f, std::abs(expected[i]) * 1e-5f))
        << "element " << i;
  }
}

int main(int argc, char **argv) {
  try {
    parse_arguments(&argc, argv);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "hip_rccl_test: %s\n", ex.what());
    return 2;
  }
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
