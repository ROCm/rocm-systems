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

#ifndef ROCSHMEM_BOOTSTRAP_TLS_HPP_
#define ROCSHMEM_BOOTSTRAP_TLS_HPP_

// The bootstrap TLS design (TLS 1.3 external PSK over the bootstrap socket,
// HKDF-derived key, SSL_session_reused() authentication check, no session
// tickets) follows NCCL's src/misc/crypt.cc (Apache-2.0, NVIDIA), as carried
// in RCCL. The implementation is in tls_openssl.cpp, which is licensed under
// Apache-2.0; see LICENSE.md.

/*
 * Authenticated bootstrap sockets: TLS 1.3 with an external pre-shared key.
 *
 * Protocol (shared by every implementation of this interface, so they
 * interoperate):
 *   - TLS 1.3 only, cipher suite TLS_AES_128_GCM_SHA256.
 *   - External PSK with (EC)DHE key exchange (psk_dhe_ke) for forward secrecy.
 *   - PSK identity kPskIdentity. Session key = HKDF-SHA256(IKM = user secret,
 *     no salt, info = kHkdfInfo, L = 32).
 *   - The server issues no session tickets.
 *   - A handshake only counts as authenticated if the external PSK was used
 *     (SSL_session_reused() == 1); certificate handshakes are refused.
 *
 * The connection hello (magic + SocketType) is sent inside the TLS channel by
 * Socket; this layer knows nothing about it.
 */

#include <cstddef>
#include <memory>
#include <string>

namespace rocshmem {
namespace tls {

constexpr size_t kMinPskBytes = 32;
constexpr const char kPskIdentity[] = "rocshmem-psk-v1";
constexpr const char kHkdfInfo[] = "rocSHMEM bootstrap PSK v1";

enum class Status {
  Ok,          // operation complete (send/recv: *offset advanced as far as possible)
  InProgress,  // handshake needs more socket progress; call again
  Closed,      // peer closed the connection
  Error,       // failure; the connection must be dropped
};

// Non-blocking byte transport a Session runs TLS records over. Same contract
// as Socket::progressRaw: move as many bytes as possible without blocking and
// advance *offset; return false on a hard socket error or abort; set *closed
// (receive only) when the peer closed.
class Transport {
 public:
  virtual ~Transport() = default;
  virtual bool rawSend(const void* ptr, int size, int* offset) = 0;
  virtual bool rawRecv(void* ptr, int size, int* offset, int* closed) = 0;
  // Human-readable peer address for log messages.
  virtual const char* peerName(char* buf, size_t len) = 0;
};

// True if this build has a TLS backend.
bool available();

// True if TLS can be used in this process: the build has a TLS backend and
// its runtime libraries load on this node. Loads them on first call. Never
// logs; on false, *reason (if not null) explains why, for the caller to report.
bool supported(std::string* reason = nullptr);

// Install the process-wide PSK (NUL-terminated, >= kMinPskBytes), or clear it
// when psk is nullptr. Loads the TLS library and derives the session key
// eagerly so configuration errors surface here, not at first connection.
// On Error the previous key is cleared, never left half-configured.
Status setPsk(const char* psk);

// True if a PSK is installed; new bootstrap connections then use TLS.
bool enabled();

// TLS state for one connection. Owned by its Socket; holds a non-owning
// pointer to the Transport, which must outlive it.
class Session {
 public:
  virtual ~Session() = default;
  // Advance the handshake without blocking. Ok once complete and the peer has
  // proven possession of the PSK; InProgress to be called again; Error to
  // reject the peer.
  virtual Status handshake() = 0;
  // Encrypt/decrypt application data. Ok means *offset advanced as far as the
  // socket allowed (possibly not to size); call again until it reaches size.
  virtual Status send(const void* ptr, int size, int* offset) = 0;
  virtual Status recv(void* ptr, int size, int* offset) = 0;
};

// Create client (isServer=false) or server state for a new connection.
// Returns nullptr if no PSK is installed or on failure (already logged).
std::unique_ptr<Session> createSession(Transport* transport, bool isServer);

}  // namespace tls
}  // namespace rocshmem

#endif  // ROCSHMEM_BOOTSTRAP_TLS_HPP_
