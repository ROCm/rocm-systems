/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cmd_options.hh>
#include <hip_test_common.hh>
#include <hip_test_params.hh>
#include <resource_guards.hh>

#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-function"

#if defined(_WIN32)
#if defined(_WIN64)
typedef __int64 ssize_t;
#else   // !_WIN64
typedef __int32 ssize_t;
#endif  // !_WIN64
#endif  /*_WIN32*/

inline double GetGigabytesPerSecond(size_t bytes, float time_ms) {
  constexpr double kBytesPerGigabyte = 1'000'000'000.0;
  return (static_cast<double>(bytes) / kBytesPerGigabyte) /
         (static_cast<double>(time_ms) / 1000.0);
}

inline std::string FormatGigabytesPerSecond(size_t bytes, float time_ms) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(2)
      << GetGigabytesPerSecond(bytes, time_ms);
  return out.str();
}

class Timer {
 public:
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;

 protected:
  Timer(float& time, hipStream_t stream) : time_(time), stream_(stream) {}

  void Record(float time) { time_ += time; }

  hipStream_t GetStream() const { return stream_; }

 private:
  float& time_;
  hipStream_t stream_;
};

class EventTimer : public Timer {
 public:
  EventTimer(float& time, hipStream_t stream = nullptr) : Timer(time, stream) {
    HIP_CHECK(hipEventCreate(&start_));
    HIP_CHECK(hipEventCreate(&stop_));
    HIP_CHECK(hipEventRecord(start_, GetStream()));
  }

  ~EventTimer() {
    hipError_t error;  // to avoid compiler warnings

    error = hipEventRecord(stop_, GetStream());
    error = hipEventSynchronize(stop_);

    float ms;
    error = hipEventElapsedTime(&ms, start_, stop_);
    Record(ms);

    error = hipEventDestroy(start_);
    error = hipEventDestroy(stop_);
  }

 private:
  hipEvent_t start_;
  hipEvent_t stop_;
};

class CpuTimer : public Timer {
 public:
  CpuTimer(float& time, hipStream_t stream = nullptr) : Timer(time, stream) {
    start_ = std::chrono::steady_clock::now();
  }

  ~CpuTimer() {
    hipError_t error;  // to avoid compiler warnings
    error = hipStreamSynchronize(GetStream());

    stop_ = std::chrono::steady_clock::now();

    std::chrono::duration<float, std::milli> ms = stop_ - start_;
    Record(ms.count());
  }

 private:
  std::chrono::time_point<std::chrono::steady_clock> start_;
  std::chrono::time_point<std::chrono::steady_clock> stop_;
};

template <typename Derived> class Benchmark {
 public:
  Benchmark()
      : iterations_(TestParameterStore::instance().getPerfIterationsForCurrentLevel()),
        warmups_(TestParameterStore::instance().getPerfWarmupsForCurrentLevel()),
        display_output_(!cmd_options.no_display),
        progress_bar_(cmd_options.progress) {
    benchmark_name_ = Catch::getResultCapture().getCurrentTestName();
  }

  Benchmark(const Benchmark&) = delete;
  Benchmark& operator=(const Benchmark&) = delete;

  static constexpr ssize_t kWarmup = -1;

  void Configure(size_t iterations, size_t warmups) {
    iterations_ = iterations;
    warmups_ = warmups;
  }

  void AddSectionName(const std::string& section_name) { benchmark_name_ += "/" + section_name; }

  using ModifierSignature = std::function<float(float)>;
  void RegisterModifier(const ModifierSignature& modifier) { modifier_ = modifier; }

  using StatsSuffixSignature = std::function<std::string(float)>;
  void RegisterStatsSuffix(const StatsSuffixSignature& stats_suffix) {
    stats_suffix_ = stats_suffix;
  }

  void RegisterBandwidth(size_t bytes) { bandwidth_bytes_ = bytes; }

  void SetDisplayOutput(bool display_output) { display_output_ = display_output; }

  template <typename... Args> std::tuple<float, float, float, float> Run(Args&&... args) {
    AddSectionName(std::to_string(iterations_));
    AddSectionName(std::to_string(warmups_));

    auto& derived = static_cast<Derived&>(*this);

    current_ = kWarmup;
    for (size_t i = 0u; i < warmups_; ++i) {
      PrintProgress("warmup", static_cast<int>(100.f * (i + 1) / warmups_));
      derived(args...);
    }
    time_ = .0;

    std::vector<float> samples;
    samples.reserve(iterations_);

    for (current_ = 0; current_ < iterations_; ++current_) {
      PrintProgress("measurement", static_cast<int>(100.f * (current_ + 1) / iterations_));
      derived(args...);
      if (modifier_) time_ = modifier_(time_);
      samples.push_back(time_);
      time_ = .0;
    }

    float sum = std::accumulate(cbegin(samples), cend(samples), .0);
    float mean = sum / samples.size();

    float deviation =
        std::accumulate(cbegin(samples), cend(samples), .0,
                        [mean](float sum, float next) { return sum + std::pow(next - mean, 2); });
    deviation = sqrt(deviation / samples.size());

    float best = *std::min_element(cbegin(samples), cend(samples));
    float worst = *std::max_element(cbegin(samples), cend(samples));

    PrintStats(mean, deviation, best, worst);

    return {mean, deviation, best, worst};
  }

 protected:
  template <bool event_based>
  using TimerType = std::conditional_t<event_based, EventTimer, CpuTimer>;

  template <bool event_based = false>
  std::unique_ptr<TimerType<event_based>> GetTimer(hipStream_t stream = nullptr) {
    return std::make_unique<TimerType<event_based>>(time_, stream);
  }

  float time() const { return time_; }

  size_t iterations() const { return iterations_; }

  size_t warmups() const { return warmups_; }

  ssize_t current() const { return current_; }

 private:
  std::string benchmark_name_;
  float time_;
  size_t iterations_;
  size_t warmups_;
  ssize_t current_;
  bool display_output_;
  bool progress_bar_;
  size_t bandwidth_bytes_ = 0;

  ModifierSignature modifier_;
  StatsSuffixSignature stats_suffix_;

  void Print(const std::string& out = "") {
    if (!display_output_) return;
    std::cout << "\r" << std::setw(110) << std::left << benchmark_name_ << "\t|\t" << out
              << std::flush;
  }

  void PrintProgress(const std::string& name, int progress) {
    if (!(display_output_ && progress_bar_)) return;
    Print(name + ": [" + std::to_string(progress) + "%]");
  }

  void PrintStats(float mean, float deviation, float best, float worst) {
    if (!display_output_) return;
    std::string stats = "Average time: " + std::to_string(mean) +
                        " ms, Standard deviation: " + std::to_string(deviation) +
                        " ms, Fastest: " + std::to_string(best) +
                        " ms, Slowest: " + std::to_string(worst) + " ms";
    if (bandwidth_bytes_ != 0) {
      stats += ", Bandwidth: " + FormatGigabytesPerSecond(bandwidth_bytes_, mean) + " GB/s";
    }
    if (stats_suffix_) {
      stats += stats_suffix_(mean);
    }
    Print(stats + "\n");
  }
};

constexpr bool kTimerTypeCpu = false;
constexpr bool kTimerTypeEvent = true;

#define TIMED_SECTION_STREAM(TIMER_TYPE, STREAM)                                                   \
  if (auto _ = this->template GetTimer<TIMER_TYPE>(STREAM); true)
#define TIMED_SECTION(TIMER_TYPE) TIMED_SECTION_STREAM(TIMER_TYPE, nullptr)

constexpr size_t operator"" _KB(unsigned long long int kb) { return kb << 10; }

constexpr size_t operator"" _MB(unsigned long long int mb) { return mb << 20; }

constexpr size_t operator"" _GB(unsigned long long int gb) { return gb << 30; }

static std::string GetAllocationSectionName(LinearAllocs allocation_type) {
  switch (allocation_type) {
    case LinearAllocs::malloc:
      return "host pageable";
    case LinearAllocs::hipHostMalloc:
      return "host pinned";
    case LinearAllocs::hipMalloc:
      return "device malloc";
    case LinearAllocs::hipMallocManaged:
      return "managed";
    default:
      return "unknown alloc type";
  }
}
