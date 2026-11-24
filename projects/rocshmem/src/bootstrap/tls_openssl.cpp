/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * This file is based on NCCL's src/misc/crypt.cc (as carried in RCCL,
 * projects/rccl/src/misc/crypt.cc). Modified by AMD for rocSHMEM:
 * reimplemented against rocSHMEM's tls::Session/tls::Transport interface
 * (tls.hpp); connection hello handling moved to Socket; key derived when
 * rocshmem_set_encryption() is called; rocSHMEM PSK identity and HKDF
 * label; no Windows support.
 *************************************************************************/

/*
 * OpenSSL 3 implementation of the bootstrap TLS interface (tls.hpp).
 *
 * The protocol is the one documented in tls.hpp: TLS 1.3 only, a single
 * cipher suite, an external PSK (RFC 8446 section 2.2) offered through
 * OpenSSL's PSK session callbacks, psk_dhe_ke only, and HKDF-SHA256
 * (RFC 5869) from the user secret to the PSK. A handshake is accepted only if
 * OpenSSL reports that the external PSK was used.
 *
 * OpenSSL is not a link-time dependency: libssl.so.3 and libcrypto.so.3 are
 * loaded with dlopen() the first time a key is installed, and every OpenSSL
 * function is called through the OpenSsl function table below. The headers
 * are used only for types, constants and function signatures.
 *
 * TLS records travel over the Socket's own non-blocking I/O through a custom
 * BIO, so the handshake and record layer advance in small non-blocking steps
 * inside the Socket state machine.
 */

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "log.hpp"
#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "tls.hpp"

#if !defined(ROCSHMEM_TLS_BACKEND_OPENSSL3)
#error "tls_openssl.cpp requires ROCSHMEM_TLS_BACKEND=OPENSSL3"
#endif

#include <openssl/bio.h>
#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/kdf.h>
#include <openssl/opensslv.h>
#include <openssl/params.h>
#include <openssl/ssl.h>

#if OPENSSL_VERSION_MAJOR != 3
#error "rocSHMEM bootstrap TLS requires OpenSSL 3"
#endif

namespace rocshmem {
namespace tls {
namespace {

constexpr size_t kKeyBytes = 32;                       // HKDF output = TLS 1.3 PSK (SHA-256 sized)
constexpr const char kCipherSuite[] = "TLS_AES_128_GCM_SHA256";
constexpr unsigned char kCipherId[2] = {0x13, 0x01};   // TLS_AES_128_GCM_SHA256 (RFC 8446 B.4)

// ---------------------------------------------------------------------------
// OpenSSL entry points, resolved at runtime.
// ---------------------------------------------------------------------------
struct OpenSsl {
  // libcrypto
  decltype(&::BIO_get_new_index) BIO_get_new_index;
  decltype(&::BIO_meth_new) BIO_meth_new;
  decltype(&::BIO_meth_free) BIO_meth_free;
  decltype(&::BIO_meth_set_write) BIO_meth_set_write;
  decltype(&::BIO_meth_set_read) BIO_meth_set_read;
  decltype(&::BIO_meth_set_ctrl) BIO_meth_set_ctrl;
  decltype(&::BIO_new) BIO_new;
  decltype(&::BIO_set_init) BIO_set_init;
  decltype(&::BIO_set_data) BIO_set_data;
  decltype(&::BIO_get_data) BIO_get_data;
  decltype(&::BIO_set_flags) BIO_set_flags;
  decltype(&::BIO_clear_flags) BIO_clear_flags;
  decltype(&::ERR_get_error) ERR_get_error;
  decltype(&::ERR_clear_error) ERR_clear_error;
  decltype(&::ERR_error_string_n) ERR_error_string_n;
  decltype(&::EVP_KDF_fetch) EVP_KDF_fetch;
  decltype(&::EVP_KDF_free) EVP_KDF_free;
  decltype(&::EVP_KDF_CTX_new) EVP_KDF_CTX_new;
  decltype(&::EVP_KDF_CTX_free) EVP_KDF_CTX_free;
  decltype(&::EVP_KDF_derive) EVP_KDF_derive;
  decltype(&::OSSL_PARAM_construct_utf8_string) OSSL_PARAM_construct_utf8_string;
  decltype(&::OSSL_PARAM_construct_octet_string) OSSL_PARAM_construct_octet_string;
  decltype(&::OSSL_PARAM_construct_end) OSSL_PARAM_construct_end;
  decltype(&::OPENSSL_cleanse) OPENSSL_cleanse;
  decltype(&::CRYPTO_memcmp) CRYPTO_memcmp;
  // libssl
  decltype(&::OPENSSL_init_ssl) OPENSSL_init_ssl;
  decltype(&::TLS_client_method) TLS_client_method;
  decltype(&::TLS_server_method) TLS_server_method;
  decltype(&::SSL_CTX_new) SSL_CTX_new;
  decltype(&::SSL_CTX_free) SSL_CTX_free;
  decltype(&::SSL_CTX_ctrl) SSL_CTX_ctrl;
  decltype(&::SSL_CTX_set_ciphersuites) SSL_CTX_set_ciphersuites;
  decltype(&::SSL_CTX_clear_options) SSL_CTX_clear_options;
  decltype(&::SSL_CTX_set_num_tickets) SSL_CTX_set_num_tickets;
  decltype(&::SSL_CTX_set_verify) SSL_CTX_set_verify;
  decltype(&::SSL_CTX_set_psk_use_session_callback) SSL_CTX_set_psk_use_session_callback;
  decltype(&::SSL_CTX_set_psk_find_session_callback) SSL_CTX_set_psk_find_session_callback;
  decltype(&::SSL_new) SSL_new;
  decltype(&::SSL_free) SSL_free;
  decltype(&::SSL_set_bio) SSL_set_bio;
  decltype(&::SSL_set_connect_state) SSL_set_connect_state;
  decltype(&::SSL_set_accept_state) SSL_set_accept_state;
  decltype(&::SSL_do_handshake) SSL_do_handshake;
  decltype(&::SSL_session_reused) SSL_session_reused;
  decltype(&::SSL_get_error) SSL_get_error;
  decltype(&::SSL_read_ex) SSL_read_ex;
  decltype(&::SSL_write_ex) SSL_write_ex;
  decltype(&::SSL_CIPHER_find) SSL_CIPHER_find;
  decltype(&::SSL_SESSION_new) SSL_SESSION_new;
  decltype(&::SSL_SESSION_free) SSL_SESSION_free;
  decltype(&::SSL_SESSION_set1_master_key) SSL_SESSION_set1_master_key;
  decltype(&::SSL_SESSION_set_cipher) SSL_SESSION_set_cipher;
  decltype(&::SSL_SESSION_set_protocol_version) SSL_SESSION_set_protocol_version;
};

// Failures are recorded in `error` (first one wins) rather than logged:
// supported() is a query and must stay quiet; rocshmem_set_encryption()
// reports the reason when a key was actually requested.
template <typename Fn>
bool resolve(void* lib, const char* libName, const char* symbol, Fn& fn, std::string& error) {
  fn = reinterpret_cast<Fn>(dlsym(lib, symbol));
  if (fn == nullptr) {
    if (error.empty()) {
      error = std::string(libName) + " does not provide " + symbol + " (OpenSSL 3.0 or newer is required)";
    }
    return false;
  }
  return true;
}

std::string loadFailure(const char* lib) {
  const char* detail = dlerror();
  return std::string("the OpenSSL 3 runtime library ") + lib + " could not be loaded (" +
         (detail ? detail : "not found") + "); install OpenSSL 3 on this node";
}

bool loadOpenSsl(OpenSsl& o, std::string& error) {
  static constexpr const char* kCrypto = "libcrypto.so.3";
  static constexpr const char* kSsl = "libssl.so.3";
  void* crypto = dlopen(kCrypto, RTLD_NOW | RTLD_LOCAL);
  if (crypto == nullptr) {
    error = loadFailure(kCrypto);
    return false;
  }
  void* ssl = dlopen(kSsl, RTLD_NOW | RTLD_LOCAL);
  if (ssl == nullptr) {
    error = loadFailure(kSsl);
    dlclose(crypto);
    return false;
  }
  bool ok = true;
#define ROCSHMEM_TLS_RESOLVE(lib, libName, sym) ok = resolve(lib, libName, #sym, o.sym, error) && ok
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_get_new_index);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_meth_new);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_meth_free);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_meth_set_write);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_meth_set_read);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_meth_set_ctrl);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_new);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_set_init);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_set_data);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_get_data);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_set_flags);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, BIO_clear_flags);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, ERR_get_error);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, ERR_clear_error);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, ERR_error_string_n);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, EVP_KDF_fetch);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, EVP_KDF_free);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, EVP_KDF_CTX_new);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, EVP_KDF_CTX_free);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, EVP_KDF_derive);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, OSSL_PARAM_construct_utf8_string);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, OSSL_PARAM_construct_octet_string);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, OSSL_PARAM_construct_end);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, OPENSSL_cleanse);
  ROCSHMEM_TLS_RESOLVE(crypto, kCrypto, CRYPTO_memcmp);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, OPENSSL_init_ssl);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, TLS_client_method);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, TLS_server_method);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_new);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_free);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_ctrl);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_set_ciphersuites);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_clear_options);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_set_num_tickets);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_set_verify);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_set_psk_use_session_callback);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CTX_set_psk_find_session_callback);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_new);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_free);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_set_bio);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_set_connect_state);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_set_accept_state);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_do_handshake);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_session_reused);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_get_error);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_read_ex);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_write_ex);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_CIPHER_find);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_SESSION_new);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_SESSION_free);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_SESSION_set1_master_key);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_SESSION_set_cipher);
  ROCSHMEM_TLS_RESOLVE(ssl, kSsl, SSL_SESSION_set_protocol_version);
#undef ROCSHMEM_TLS_RESOLVE
  if (!ok) {
    o = OpenSsl{};
    dlclose(ssl);
    dlclose(crypto);
  }
  // On success both libraries stay loaded for the life of the process.
  return ok;
}

// ---------------------------------------------------------------------------
// Process-wide state: OpenSSL entry points, the two SSL_CTXs, the BIO method
// and the derived PSK. Everything except the key is created once and kept
// until exit. The key is only changed before rocSHMEM initialization (see
// rocshmem_set_encryption), so the PSK callbacks read it without the lock.
// ---------------------------------------------------------------------------
class Context {
 public:
  static Context& get() {
    static Context instance;
    return instance;
  }

  std::mutex lock;
  OpenSsl ossl{};
  bool initialized = false;
  SSL_CTX* clientCtx = nullptr;
  SSL_CTX* serverCtx = nullptr;
  BIO_METHOD* bioMethod = nullptr;
  unsigned char key[kKeyBytes] = {};
  bool haveKey = false;
  std::string initError;  // why initialize() last failed

  bool initialize();               // lock held
  bool deriveKey(const char* psk); // lock held
  void wipeKey();                  // lock held

 private:
  bool configureContext(SSL_CTX* ctx);
};

// One TLS connection over a tls::Transport.
class OpenSslSession final : public Session {
 public:
  OpenSslSession(Context& c, Transport* t) : ctx_(c), transport_(t) {}
  ~OpenSslSession() override {
    if (ssl_ != nullptr) ctx_.ossl.SSL_free(ssl_);  // also frees the BIO
  }
  OpenSslSession(const OpenSslSession&) = delete;
  OpenSslSession& operator=(const OpenSslSession&) = delete;

  bool open(bool isServer);
  Status handshake() override;
  Status send(const void* ptr, int size, int* offset) override;
  Status recv(void* ptr, int size, int* offset) override;

  // BIO callbacks (static so OpenSSL can call them).
  static int bioWrite(BIO* bio, const char* data, int len);
  static int bioRead(BIO* bio, char* data, int len);
  static long bioCtrl(BIO* bio, int cmd, long num, void* ptr);

 private:
  // Outcome of the last transport call made on OpenSSL's behalf.
  void resetTransportState() {
    transportFailed_ = false;
    transportClosed_ = false;
  }
  Status classifyIoFailure(int rc, const char* what);
  void logOpenSslError(const char* what, int sslError);

  Context& ctx_;
  Transport* transport_;
  SSL* ssl_ = nullptr;
  bool handshakeDone_ = false;
  bool transportFailed_ = false;
  bool transportClosed_ = false;
};

// --- PSK callbacks --------------------------------------------------------

// Build the resumption-style session OpenSSL uses to carry an external PSK.
SSL_SESSION* makePskSession(SSL* ssl) {
  Context& c = Context::get();
  OpenSsl& o = c.ossl;
  const SSL_CIPHER* cipher = o.SSL_CIPHER_find(ssl, kCipherId);
  SSL_SESSION* session = o.SSL_SESSION_new();
  if (session == nullptr) return nullptr;
  if (cipher == nullptr || o.SSL_SESSION_set1_master_key(session, c.key, sizeof(c.key)) != 1 ||
      o.SSL_SESSION_set_cipher(session, cipher) != 1 ||
      o.SSL_SESSION_set_protocol_version(session, TLS1_3_VERSION) != 1) {
    o.SSL_SESSION_free(session);
    return nullptr;
  }
  return session;
}

// Client: offer our identity and PSK.
int pskUseSession(SSL* ssl, const EVP_MD* /*md*/, const unsigned char** id, size_t* idLen, SSL_SESSION** session) {
  *session = makePskSession(ssl);
  if (*session == nullptr) return 0;
  *id = reinterpret_cast<const unsigned char*>(kPskIdentity);
  *idLen = sizeof(kPskIdentity) - 1;
  return 1;
}

// Server: accept only our identity (constant-time compare). Returning 1 with
// no session means "unknown identity" and lets the handshake fail normally.
int pskFindSession(SSL* ssl, const unsigned char* id, size_t idLen, SSL_SESSION** session) {
  *session = nullptr;
  OpenSsl& o = Context::get().ossl;
  if (idLen == sizeof(kPskIdentity) - 1 && o.CRYPTO_memcmp(id, kPskIdentity, idLen) == 0) {
    *session = makePskSession(ssl);
    if (*session == nullptr) return 0;
  }
  return 1;
}

// --- Context --------------------------------------------------------------

bool Context::configureContext(SSL_CTX* c) {
  if (c == nullptr) return false;
  // TLS 1.3 only, one cipher suite.
  if (ossl.SSL_CTX_ctrl(c, SSL_CTRL_SET_MIN_PROTO_VERSION, TLS1_3_VERSION, nullptr) != 1) return false;
  if (ossl.SSL_CTX_ctrl(c, SSL_CTRL_SET_MAX_PROTO_VERSION, TLS1_3_VERSION, nullptr) != 1) return false;
  if (ossl.SSL_CTX_set_ciphersuites(c, kCipherSuite) != 1) return false;
  // psk_dhe_ke only: an (EC)DHE share is always mixed in (forward secrecy).
  ossl.SSL_CTX_clear_options(c, SSL_OP_ALLOW_NO_DHE_KEX);
  return true;
}

bool Context::initialize() {
  if (initialized) return true;
  initError.clear();
  if (!loadOpenSsl(ossl, initError)) return false;
  if (ossl.OPENSSL_init_ssl(0, nullptr) != 1) {
    initError = "OpenSSL initialization (OPENSSL_init_ssl) failed";
    return false;
  }

  bioMethod = ossl.BIO_meth_new(ossl.BIO_get_new_index() | BIO_TYPE_SOURCE_SINK, "rocshmem-bootstrap");
  clientCtx = ossl.SSL_CTX_new(ossl.TLS_client_method());
  serverCtx = ossl.SSL_CTX_new(ossl.TLS_server_method());
  bool ok = bioMethod != nullptr && ossl.BIO_meth_set_write(bioMethod, OpenSslSession::bioWrite) == 1 &&
            ossl.BIO_meth_set_read(bioMethod, OpenSslSession::bioRead) == 1 &&
            ossl.BIO_meth_set_ctrl(bioMethod, OpenSslSession::bioCtrl) == 1 && configureContext(clientCtx) &&
            configureContext(serverCtx) &&
            // Connections are never resumed; tickets would only be unread
            // bytes that make a send-only client reset on close.
            ossl.SSL_CTX_set_num_tickets(serverCtx, 0) == 1;
  if (!ok) {
    initError = "OpenSSL TLS context setup failed";
    if (clientCtx) ossl.SSL_CTX_free(clientCtx);
    if (serverCtx) ossl.SSL_CTX_free(serverCtx);
    if (bioMethod) ossl.BIO_meth_free(bioMethod);
    clientCtx = serverCtx = nullptr;
    bioMethod = nullptr;
    return false;
  }
  // No certificates exist on either side. The client still demands peer
  // verification so a certificate-based handshake can never succeed; the
  // session_reused() check in handshake() is the positive proof of the PSK.
  ossl.SSL_CTX_set_verify(clientCtx, SSL_VERIFY_PEER, nullptr);
  ossl.SSL_CTX_set_verify(serverCtx, SSL_VERIFY_NONE, nullptr);
  ossl.SSL_CTX_set_psk_use_session_callback(clientCtx, pskUseSession);
  ossl.SSL_CTX_set_psk_find_session_callback(serverCtx, pskFindSession);
  initialized = true;
  return true;
}

bool Context::deriveKey(const char* psk) {
  EVP_KDF* kdf = ossl.EVP_KDF_fetch(nullptr, "HKDF", nullptr);
  EVP_KDF_CTX* kctx = kdf ? ossl.EVP_KDF_CTX_new(kdf) : nullptr;
  OSSL_PARAM params[4] = {
      ossl.OSSL_PARAM_construct_utf8_string("digest", const_cast<char*>("SHA256"), 0),
      ossl.OSSL_PARAM_construct_octet_string("key", const_cast<char*>(psk), std::strlen(psk)),
      ossl.OSSL_PARAM_construct_octet_string("info", const_cast<char*>(kHkdfInfo), sizeof(kHkdfInfo) - 1),
      ossl.OSSL_PARAM_construct_end(),
  };
  bool ok = kctx != nullptr && ossl.EVP_KDF_derive(kctx, key, sizeof(key), params) == 1;
  if (kctx) ossl.EVP_KDF_CTX_free(kctx);
  if (kdf) ossl.EVP_KDF_free(kdf);
  if (!ok) {
    LOG_WARN("bootstrap TLS: HKDF-SHA256 key derivation failed");
    wipeKey();
    return false;
  }
  haveKey = true;
  return true;
}

void Context::wipeKey() {
  if (initialized) {
    ossl.OPENSSL_cleanse(key, sizeof(key));
  } else {
    volatile unsigned char* p = key;
    for (size_t i = 0; i < sizeof(key); i++) p[i] = 0;
  }
  haveKey = false;
}

// --- Session --------------------------------------------------------------

bool OpenSslSession::open(bool isServer) {
  OpenSsl& o = ctx_.ossl;
  ssl_ = o.SSL_new(isServer ? ctx_.serverCtx : ctx_.clientCtx);
  if (ssl_ == nullptr) return false;
  BIO* bio = o.BIO_new(ctx_.bioMethod);
  if (bio == nullptr) return false;
  o.BIO_set_data(bio, this);
  o.BIO_set_init(bio, 1);
  o.SSL_set_bio(ssl_, bio, bio);  // ssl_ owns bio from here on
  if (isServer) o.SSL_set_accept_state(ssl_);
  else o.SSL_set_connect_state(ssl_);
  return true;
}

int OpenSslSession::bioWrite(BIO* bio, const char* data, int len) {
  OpenSsl& o = Context::get().ossl;
  auto* self = static_cast<OpenSslSession*>(o.BIO_get_data(bio));
  o.BIO_clear_flags(bio, BIO_FLAGS_RWS | BIO_FLAGS_SHOULD_RETRY);
  int sent = 0;
  if (!self->transport_->rawSend(data, len, &sent)) {
    self->transportFailed_ = true;
    return -1;
  }
  if (sent > 0) return sent;
  o.BIO_set_flags(bio, BIO_FLAGS_WRITE | BIO_FLAGS_SHOULD_RETRY);  // socket full: try again later
  return -1;
}

int OpenSslSession::bioRead(BIO* bio, char* data, int len) {
  OpenSsl& o = Context::get().ossl;
  auto* self = static_cast<OpenSslSession*>(o.BIO_get_data(bio));
  o.BIO_clear_flags(bio, BIO_FLAGS_RWS | BIO_FLAGS_SHOULD_RETRY);
  int got = 0;
  int closed = 0;
  if (!self->transport_->rawRecv(data, len, &got, &closed)) {
    self->transportFailed_ = true;
    return -1;
  }
  if (got > 0) return got;
  if (closed) {
    self->transportClosed_ = true;
    return 0;  // EOF
  }
  o.BIO_set_flags(bio, BIO_FLAGS_READ | BIO_FLAGS_SHOULD_RETRY);  // nothing yet: try again later
  return -1;
}

long OpenSslSession::bioCtrl(BIO* /*bio*/, int cmd, long /*num*/, void* /*ptr*/) {
  // Writes go straight to the socket, so a flush is always complete.
  return cmd == BIO_CTRL_FLUSH ? 1 : 0;
}

void OpenSslSession::logOpenSslError(const char* what, int sslError) {
  OpenSsl& o = ctx_.ossl;
  char reason[256];
  char peer[128];
  unsigned long e = o.ERR_get_error();
  if (e != 0) o.ERR_error_string_n(e, reason, sizeof(reason));
  else std::snprintf(reason, sizeof(reason), "SSL_get_error=%d", sslError);
  LOG_WARN("bootstrap TLS: %s with %s failed: %s", what, transport_->peerName(peer, sizeof(peer)), reason);
}

Status OpenSslSession::handshake() {
  if (handshakeDone_) return Status::Ok;
  OpenSsl& o = ctx_.ossl;
  resetTransportState();
  o.ERR_clear_error();
  int rc = o.SSL_do_handshake(ssl_);
  if (rc == 1) {
    // A completed handshake is only an authenticated one if the external PSK
    // was used; anything else (e.g. a certificate handshake) is rejected.
    if (o.SSL_session_reused(ssl_) != 1) {
      char peer[128];
      LOG_WARN("bootstrap TLS: handshake with %s completed without the pre-shared key; rejecting",
               transport_->peerName(peer, sizeof(peer)));
      return Status::Error;
    }
    handshakeDone_ = true;
    return Status::Ok;
  }
  if (transportFailed_) return Status::Error;
  int err = o.SSL_get_error(ssl_, rc);
  if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) return Status::InProgress;
  logOpenSslError("handshake", err);
  return Status::Error;
}

// Interpret a failed SSL_read_ex/SSL_write_ex. WANT_* means the socket could
// not move more bytes right now: report Ok with *offset as far as it got.
Status OpenSslSession::classifyIoFailure(int rc, const char* what) {
  if (transportFailed_) return Status::Error;
  int err = ctx_.ossl.SSL_get_error(ssl_, rc);
  if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) return Status::Ok;
  if (err == SSL_ERROR_ZERO_RETURN || transportClosed_) return Status::Closed;
  logOpenSslError(what, err);
  return Status::Error;
}

Status OpenSslSession::send(const void* ptr, int size, int* offset) {
  OpenSsl& o = ctx_.ossl;
  resetTransportState();
  while (*offset < size) {
    size_t n = 0;
    o.ERR_clear_error();
    int rc = o.SSL_write_ex(ssl_, static_cast<const char*>(ptr) + *offset, size - *offset, &n);
    if (rc != 1) return classifyIoFailure(rc, "send");
    *offset += static_cast<int>(n);
  }
  return Status::Ok;
}

Status OpenSslSession::recv(void* ptr, int size, int* offset) {
  OpenSsl& o = ctx_.ossl;
  resetTransportState();
  while (*offset < size) {
    size_t n = 0;
    o.ERR_clear_error();
    int rc = o.SSL_read_ex(ssl_, static_cast<char*>(ptr) + *offset, size - *offset, &n);
    if (rc != 1) return classifyIoFailure(rc, "recv");
    *offset += static_cast<int>(n);
  }
  return Status::Ok;
}

}  // namespace

// --- tls.hpp entry points -------------------------------------------------

bool available() { return true; }

bool supported(std::string* reason) {
  Context& c = Context::get();
  std::lock_guard<std::mutex> guard(c.lock);
  bool ok = c.initialize();
  if (!ok && reason != nullptr) *reason = c.initError;
  return ok;
}

Status setPsk(const char* psk) {
  Context& c = Context::get();
  std::lock_guard<std::mutex> guard(c.lock);
  c.wipeKey();
  if (psk == nullptr) return Status::Ok;
  if (std::strlen(psk) < kMinPskBytes) {
    LOG_WARN("bootstrap TLS: pre-shared key must be at least %zu bytes", kMinPskBytes);
    return Status::Error;
  }
  if (!c.initialize() || !c.deriveKey(psk)) return Status::Error;
  return Status::Ok;
}

bool enabled() {
  Context& c = Context::get();
  std::lock_guard<std::mutex> guard(c.lock);
  return c.haveKey;
}

std::unique_ptr<Session> createSession(Transport* transport, bool isServer) {
  Context& c = Context::get();
  std::lock_guard<std::mutex> guard(c.lock);
  if (!c.haveKey) return nullptr;
  auto session = std::make_unique<OpenSslSession>(c, transport);
  if (!session->open(isServer)) {
    LOG_WARN("bootstrap TLS: cannot create TLS connection state");
    return nullptr;
  }
  return session;
}

}  // namespace tls
}  // namespace rocshmem
