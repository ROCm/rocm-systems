// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Give tests that deliberately change host FP state a default environment,
// then restore the calling thread's environment on scope exit.
#pragma once

#include <cfenv>

namespace rocjitsu {

class ScopedDefaultFpEnvironment {
public:
  ScopedDefaultFpEnvironment() : saved_(std::fegetenv(&environment_) == 0) {
    if (saved_) {
      std::fesetenv(FE_DFL_ENV);
    }
  }
  ScopedDefaultFpEnvironment(const ScopedDefaultFpEnvironment &) = delete;
  ScopedDefaultFpEnvironment &operator=(const ScopedDefaultFpEnvironment &) = delete;
  ~ScopedDefaultFpEnvironment() {
    if (saved_) {
      std::fesetenv(&environment_);
    }
  }

private:
  std::fenv_t environment_{};
  bool saved_;
};

} // namespace rocjitsu
