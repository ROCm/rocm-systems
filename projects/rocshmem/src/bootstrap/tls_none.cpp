/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

// Bootstrap TLS for builds without ROCSHMEM_TLS_BACKEND: plaintext only. A PSK
// is rejected rather than ignored, so nobody believes they are authenticated
// when they are not.

#include "log.hpp"
#include "tls.hpp"

namespace rocshmem {
namespace tls {

bool available() { return false; }

bool supported(std::string* reason) {
  if (reason != nullptr) {
    *reason = "this rocSHMEM was built without bootstrap TLS support "
              "(configure with -DROCSHMEM_TLS_BACKEND=OPENSSL3)";
  }
  return false;
}

Status setPsk(const char* psk) {
  if (psk == nullptr) return Status::Ok;
  LOG_WARN("rocSHMEM was built without bootstrap TLS support (ROCSHMEM_TLS_BACKEND); "
           "a pre-shared key cannot be used");
  return Status::Error;
}

bool enabled() { return false; }

std::unique_ptr<Session> createSession(Transport*, bool) { return nullptr; }

}  // namespace tls
}  // namespace rocshmem
