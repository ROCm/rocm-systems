/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *****************************************************************************/

/*
 * Bootstrap TLS (AIROCSHMEM-562).
 *
 * Tests are written only against Socket, tls.hpp and the public API, so they
 * apply unchanged to any implementation of tls.hpp.
 *
 * The PSK is process-global, so a rocSHMEM Socket cannot act as a peer with a
 * *different* key. Those cases use SpecPeer: an independent TLS 1.3 external-PSK
 * client/server written directly against OpenSSL from the protocol described
 * in tls.hpp. Because it shares no code with the implementation under test,
 * the conformance tests here also catch an implementation that drifts from the
 * specified PSK identity, key derivation or cipher suite.
 */

#include <netinet/in.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "bootstrap/socket.hpp"
#include "bootstrap/tls.hpp"
#include "rocshmem/rocshmem.hpp"
#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)

#if defined(ROCSHMEM_TLS_BACKEND_OPENSSL3)
#include <openssl/core_names.h>
#include <openssl/err.h>
#include <openssl/kdf.h>
#include <openssl/params.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#endif

using namespace rocshmem;

namespace {

const char kSecret[] = "correct horse battery staple, 32+ bytes of PSK";
}  // namespace

#if defined(ROCSHMEM_TLS_BACKEND_OPENSSL3)

namespace {

constexpr uint64_t kMagic = 0x0123456789abcdefULL;
constexpr int64_t kTimeoutUs = 10 * 1000 * 1000;  // timeouts abort: fail loudly, never hang
const char kWrongSecret[] = "incorrect horse battery staple, also 32+ bytes";

SocketAddress loopbackAny() {
  SocketAddress a;
  std::memset(&a, 0, sizeof(a));
  a.sin.sin_family = AF_INET;
  a.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  return a;
}

int rawConnect(const SocketAddress& addr) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (::connect(fd, &addr.sa, sizeof(addr.sin)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

int rawListen(SocketAddress* addr) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  *addr = loopbackAny();
  if (fd < 0 || ::bind(fd, &addr->sa, sizeof(addr->sin)) != 0 || ::listen(fd, 16) != 0) return -1;
  socklen_t len = sizeof(addr->sin);
  ::getsockname(fd, &addr->sa, &len);
  return fd;
}

bool rawSendAll(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  while (len > 0) {
    ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
    if (n <= 0) return false;
    p += n;
    len -= n;
  }
  return true;
}

std::vector<char> hello(uint64_t magic, SocketType type) {
  std::vector<char> h(Socket::kHelloBytes);
  std::memcpy(h.data(), &magic, sizeof(magic));
  std::memcpy(h.data() + sizeof(magic), &type, sizeof(type));
  return h;
}

std::string makePayload(size_t n) {
  std::string s(n, '\0');
  for (size_t i = 0; i < n; i++) s[i] = static_cast<char>('a' + (i * 7) % 26);
  return s;
}

// Length-prefixed message, same framing as the bootstrap's netSend/netRecv.
void sendMsg(Socket& s, const std::string& payload) {
  int len = static_cast<int>(payload.size());
  s.send(&len, sizeof(len));
  s.send(const_cast<char*>(payload.data()), len);
}

std::string recvMsg(Socket& s) {
  int len = 0;
  s.recv(&len, sizeof(len));
  std::string payload(len, '\0');
  s.recv(payload.data(), len);
  return payload;
}

// ---------------------------------------------------------------------------
// SpecPeer: independent TLS 1.3 external-PSK peer (blocking, test-only).
// ---------------------------------------------------------------------------
class SpecPeer {
 public:
  // secret == nullptr: offer no PSK at all (certificate-style handshake).
  explicit SpecPeer(const char* secret, bool isServer) {
    ctx_ = SSL_CTX_new(isServer ? TLS_server_method() : TLS_client_method());
    SSL_CTX_set_min_proto_version(ctx_, TLS1_3_VERSION);
    SSL_CTX_set_max_proto_version(ctx_, TLS1_3_VERSION);
    SSL_CTX_set_ciphersuites(ctx_, "TLS_AES_128_GCM_SHA256");
    SSL_CTX_clear_options(ctx_, SSL_OP_ALLOW_NO_DHE_KEX);
    if (isServer) SSL_CTX_set_num_tickets(ctx_, 0);
    SSL_CTX_set_verify(ctx_, SSL_VERIFY_NONE, nullptr);
    if (secret != nullptr) {
      haveKey_ = deriveKey(secret, key_.data());
      SSL_CTX_set_app_data(ctx_, this);
      if (isServer) SSL_CTX_set_psk_find_session_callback(ctx_, findSession);
      else SSL_CTX_set_psk_use_session_callback(ctx_, useSession);
    }
  }
  ~SpecPeer() {
    if (ssl_) SSL_free(ssl_);
    SSL_CTX_free(ctx_);
    OPENSSL_cleanse(key_.data(), key_.size());
  }

  bool haveKey() const { return haveKey_; }

  // Run a full blocking handshake over fd. Returns true only if it completed
  // using the external PSK.
  bool handshake(int fd, bool isServer) {
    ssl_ = SSL_new(ctx_);
    SSL_set_fd(ssl_, fd);
    int rc = isServer ? SSL_accept(ssl_) : SSL_connect(ssl_);
    return rc == 1 && SSL_session_reused(ssl_) == 1;
  }

  bool write(const void* p, size_t n) {
    size_t w = 0;
    return SSL_write_ex(ssl_, p, n, &w) == 1 && w == n;
  }

  bool read(void* p, size_t n) {
    size_t got = 0;
    while (got < n) {
      size_t r = 0;
      if (SSL_read_ex(ssl_, static_cast<char*>(p) + got, n - got, &r) != 1) return false;
      got += r;
    }
    return true;
  }

 private:
  // HKDF-SHA256(IKM = secret, no salt, info = tls::kHkdfInfo, L = 32).
  static bool deriveKey(const char* secret, unsigned char* out) {
    EVP_KDF* kdf = EVP_KDF_fetch(nullptr, "HKDF", nullptr);
    EVP_KDF_CTX* kctx = EVP_KDF_CTX_new(kdf);
    OSSL_PARAM params[] = {
        OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, const_cast<char*>("SHA256"), 0),
        OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_KEY, const_cast<char*>(secret), std::strlen(secret)),
        OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_INFO, const_cast<char*>(tls::kHkdfInfo),
                                          std::strlen(tls::kHkdfInfo)),
        OSSL_PARAM_construct_end()};
    bool ok = kctx && EVP_KDF_derive(kctx, out, 32, params) == 1;
    EVP_KDF_CTX_free(kctx);
    EVP_KDF_free(kdf);
    return ok;
  }

  SSL_SESSION* session(SSL* ssl) {
    const unsigned char tlsAes128GcmSha256[] = {0x13, 0x01};
    SSL_SESSION* s = SSL_SESSION_new();
    const SSL_CIPHER* c = SSL_CIPHER_find(ssl, tlsAes128GcmSha256);
    if (!s || !c || !SSL_SESSION_set1_master_key(s, key_.data(), key_.size()) || !SSL_SESSION_set_cipher(s, c) ||
        !SSL_SESSION_set_protocol_version(s, TLS1_3_VERSION)) {
      SSL_SESSION_free(s);
      return nullptr;
    }
    return s;
  }

  static SpecPeer* self(SSL* ssl) { return static_cast<SpecPeer*>(SSL_CTX_get_app_data(SSL_get_SSL_CTX(ssl))); }

  static int useSession(SSL* ssl, const EVP_MD*, const unsigned char** id, size_t* idLen, SSL_SESSION** sess) {
    *id = reinterpret_cast<const unsigned char*>(tls::kPskIdentity);
    *idLen = std::strlen(tls::kPskIdentity);
    *sess = self(ssl)->session(ssl);
    return *sess != nullptr;
  }

  static int findSession(SSL* ssl, const unsigned char* id, size_t idLen, SSL_SESSION** sess) {
    *sess = nullptr;
    if (idLen != std::strlen(tls::kPskIdentity) || std::memcmp(id, tls::kPskIdentity, idLen) != 0) return 1;
    *sess = self(ssl)->session(ssl);
    return *sess != nullptr;
  }

  SSL_CTX* ctx_ = nullptr;
  SSL* ssl_ = nullptr;
  std::array<unsigned char, 32> key_{};
  bool haveKey_ = false;
};

// Transparent TCP relay that records what the client sends, to inspect the
// bytes an on-path observer would see.
class SniffingRelay {
 public:
  explicit SniffingRelay(const SocketAddress& upstream) : upstream_(upstream) {
    listenFd_ = rawListen(&addr_);
    thread_ = std::thread([this] { run(); });
  }
  ~SniffingRelay() {
    if (thread_.joinable()) thread_.join();
    if (listenFd_ >= 0) ::close(listenFd_);
  }
  const SocketAddress& addr() const { return addr_; }
  // Call after both endpoints have closed.
  std::vector<char> clientBytes() {
    if (thread_.joinable()) thread_.join();
    return captured_;
  }

 private:
  void run() {
    int c = ::accept(listenFd_, nullptr, nullptr);
    int u = rawConnect(upstream_);
    if (c < 0 || u < 0) return;
    pollfd fds[2] = {{c, POLLIN, 0}, {u, POLLIN, 0}};
    char buf[65536];
    for (;;) {
      if (::poll(fds, 2, 20000) <= 0) break;
      bool done = false;
      for (int i = 0; i < 2 && !done; i++) {
        if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
        ssize_t n = ::recv(fds[i].fd, buf, sizeof(buf), 0);
        if (n <= 0) {
          done = true;
          break;
        }
        if (i == 0) captured_.insert(captured_.end(), buf, buf + n);
        if (!rawSendAll(fds[1 - i].fd, buf, n)) done = true;
      }
      if (done) break;
    }
    ::close(c);
    ::close(u);
  }

  SocketAddress upstream_;
  SocketAddress addr_;
  int listenFd_ = -1;
  std::thread thread_;
  std::vector<char> captured_;
};

bool contains(const std::vector<char>& hay, const void* needle, size_t n) {
  const char* p = static_cast<const char*>(needle);
  return std::search(hay.begin(), hay.end(), p, p + n) != hay.end();
}

// ---------------------------------------------------------------------------
// Fixture: TLS listener keyed with kSecret.
// ---------------------------------------------------------------------------
class BootstrapTlsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The reference peer writes with plain write(); a peer we drop mid-handshake
    // must not kill the test with SIGPIPE. (The library uses MSG_NOSIGNAL.)
    oldSigpipe_ = ::signal(SIGPIPE, SIG_IGN);
    ASSERT_TRUE(tls::available());
    ASSERT_EQ(tls::setPsk(kSecret), tls::Status::Ok);
    ASSERT_TRUE(tls::enabled());
    SocketAddress any = loopbackAny();
    listener_ = std::make_unique<Socket>(&any, kMagic, SocketTypeBootstrap, &abortFlag_);
    listener_->bindAndListen();
    ASSERT_EQ(listener_->getState(), SocketStateReady);
    listenAddr_ = listener_->getAddr();
  }

  void TearDown() override {
    listener_.reset();
    for (int fd : rawFds_) ::close(fd);
    tls::setPsk(nullptr);
    ::signal(SIGPIPE, oldSigpipe_);
  }

  int connectRaw() {
    int fd = rawConnect(listenAddr_);
    EXPECT_GE(fd, 0) << "errno " << errno;
    rawFds_.push_back(fd);
    return fd;
  }

  std::future<std::string> startAcceptor() {
    return std::async(std::launch::async, [this]() {
      Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, &abortFlag_);
      sock.accept(listener_.get(), kTimeoutUs);
      if (sock.getState() != SocketStateReady) return std::string("<not ready>");
      return recvMsg(sock);
    });
  }

  // A keyed rocSHMEM client connects (to `to`, default the listener) and sends payload.
  void goodClient(const std::string& payload, const SocketAddress* to = nullptr) {
    Socket client(to ? to : &listenAddr_, kMagic, SocketTypeBootstrap, &abortFlag_);
    client.connect(kTimeoutUs);
    ASSERT_EQ(client.getState(), SocketStateReady);
    sendMsg(client, payload);
  }

  // The listener must drop whatever `badPeer` does and then serve a good client.
  bool badPeerThenGoodPeer(const std::function<void()>& badPeer) {
    auto acceptor = startAcceptor();
    badPeer();
    const std::string payload = "good-peer-payload";
    goodClient(payload);
    return acceptor.get() == payload;
  }

  volatile uint32_t abortFlag_ = 0;
  std::unique_ptr<Socket> listener_;
  SocketAddress listenAddr_;
  std::vector<int> rawFds_;
  sighandler_t oldSigpipe_ = SIG_DFL;
};

}  // namespace

TEST_F(BootstrapTlsTest, KeyedPeersExchangeData) {
  // Larger than a TLS record (16 KiB) and a socket buffer, to exercise record
  // reassembly and partial writes.
  const std::string payload = makePayload(1 << 20);
  auto acceptor = startAcceptor();
  goodClient(payload);
  EXPECT_EQ(acceptor.get(), payload);
}

TEST_F(BootstrapTlsTest, WireCarriesNoPlaintextMagicOrPayload) {
  SniffingRelay relay(listenAddr_);
  const std::string payload = "secret-bootstrap-payload-0123456789";
  auto acceptor = startAcceptor();
  goodClient(payload, &relay.addr());
  ASSERT_EQ(acceptor.get(), payload);

  std::vector<char> wire = relay.clientBytes();
  ASSERT_FALSE(wire.empty());
  EXPECT_EQ(static_cast<unsigned char>(wire[0]), 0x16) << "first record should be a TLS handshake";
  EXPECT_FALSE(contains(wire, &kMagic, sizeof(kMagic))) << "bootstrap magic visible on the wire";
  EXPECT_FALSE(contains(wire, payload.data(), payload.size())) << "payload visible on the wire";
}

TEST_F(BootstrapTlsTest, PlaintextHelloIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    auto h = hello(kMagic, SocketTypeBootstrap);
    rawSendAll(connectRaw(), h.data(), h.size());
  }));
}

TEST_F(BootstrapTlsTest, GarbageIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    const char req[] = "GET / HTTP/1.1\r\nHost: x\r\n\r\n";
    rawSendAll(connectRaw(), req, sizeof(req) - 1);
  }));
}

TEST_F(BootstrapTlsTest, CloseBeforeHandshakeIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    ::close(connectRaw());
    rawFds_.pop_back();
  }));
}

TEST_F(BootstrapTlsTest, StalledHandshakeIsDiscardedAfterTimeout) {
  auto start = std::chrono::steady_clock::now();
  EXPECT_TRUE(badPeerThenGoodPeer([this] { connectRaw(); }));  // connect, then say nothing
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(ROCSHMEM_SOCKET_HELLO_TIMEOUT_MS));
}

// --- Conformance / mixed-key cases, using the independent SpecPeer --------

TEST_F(BootstrapTlsTest, SpecClientWithCorrectKeyIsAccepted) {
  auto acceptor = startAcceptor();
  const std::string payload = "from-spec-client";
  bool ok;
  {
    SpecPeer peer(kSecret, /*isServer=*/false);
    ASSERT_TRUE(peer.haveKey());
    auto h = hello(kMagic, SocketTypeBootstrap);
    int len = static_cast<int>(payload.size());
    ok = peer.handshake(connectRaw(), false) && peer.write(h.data(), h.size()) && peer.write(&len, sizeof(len)) &&
         peer.write(payload.data(), payload.size());
  }
  // On failure, release the acceptor with a rocSHMEM client so the test
  // reports a failure instead of the acceptor timing out and aborting.
  if (!ok) goodClient("released-after-spec-client-failed");
  EXPECT_TRUE(ok) << "implementation does not interoperate with the spec peer (identity/HKDF/cipher)";
  EXPECT_EQ(acceptor.get(), payload);
}

TEST_F(BootstrapTlsTest, SpecClientWithWrongKeyIsRejected) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    SpecPeer peer(kWrongSecret, /*isServer=*/false);
    EXPECT_FALSE(peer.handshake(connectRaw(), false));
  }));
}

TEST_F(BootstrapTlsTest, SpecClientWithoutPskIsRejected) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    SpecPeer peer(nullptr, /*isServer=*/false);
    EXPECT_FALSE(peer.handshake(connectRaw(), false));
  }));
}

TEST_F(BootstrapTlsTest, CorrectKeyWrongMagicIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    SpecPeer peer(kSecret, /*isServer=*/false);
    ASSERT_TRUE(peer.handshake(connectRaw(), false));
    auto h = hello(kMagic ^ 1, SocketTypeBootstrap);
    peer.write(h.data(), h.size());
  }));
}

TEST_F(BootstrapTlsTest, RocshmemClientTalksToSpecServer) {
  SocketAddress addr;
  int lfd = rawListen(&addr);
  ASSERT_GE(lfd, 0);
  auto server = std::async(std::launch::async, [lfd]() {
    int fd = ::accept(lfd, nullptr, nullptr);
    SpecPeer peer(kSecret, /*isServer=*/true);
    std::vector<char> got(Socket::kHelloBytes);
    bool ok = peer.handshake(fd, true) && peer.read(got.data(), got.size());
    ::close(fd);
    return ok ? got : std::vector<char>();
  });
  {
    Socket client(&addr, kMagic, SocketTypeBootstrap, &abortFlag_);
    client.connect(kTimeoutUs);
    EXPECT_EQ(client.getState(), SocketStateReady);
    EXPECT_EQ(server.get(), hello(kMagic, SocketTypeBootstrap));
  }
  ::close(lfd);
}

TEST_F(BootstrapTlsTest, KeyedClientIsRejectedByPlaintextListener) {
  // Listener and acceptor created without a key; the keyed client is the
  // independent SpecPeer since the PSK is process-global.
  tls::setPsk(nullptr);
  SocketAddress any = loopbackAny();
  Socket plain(&any, kMagic, SocketTypeBootstrap, &abortFlag_);
  plain.bindAndListen();
  SocketAddress plainAddr = plain.getAddr();
  auto acceptor = std::async(std::launch::async, [&]() {
    Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, &abortFlag_);
    sock.accept(&plain, kTimeoutUs);
    return sock.getState() == SocketStateReady ? recvMsg(sock) : std::string("<not ready>");
  });
  {
    // The plaintext listener reads the ClientHello as a bad magic and drops it.
    SpecPeer peer(kSecret, /*isServer=*/false);
    int fd = rawConnect(plainAddr);
    ASSERT_GE(fd, 0);
    EXPECT_FALSE(peer.handshake(fd, false));
    ::close(fd);
  }
  Socket client(&plainAddr, kMagic, SocketTypeBootstrap, &abortFlag_);
  client.connect(kTimeoutUs);
  sendMsg(client, "plain-ok");
  EXPECT_EQ(acceptor.get(), "plain-ok");
}

// --- Session-level cases ----------------------------------------------------
// A failing client-side handshake aborts the process at the Socket level (by
// design: a rank that cannot reach its peers cannot continue), so these drive
// tls::Session directly over a socketpair.

namespace {

// tls::Transport over a plain non-blocking fd; `fail` simulates an abort or
// socket error.
class FdTransport : public tls::Transport {
 public:
  explicit FdTransport(int fd, std::atomic<bool>* fail = nullptr) : fd_(fd), fail_(fail) {}
  bool rawSend(const void* p, int size, int* off) override {
    if (fail_ && fail_->load()) return false;
    while (*off < size) {
      ssize_t n = ::send(fd_, static_cast<const char*>(p) + *off, size - *off, MSG_DONTWAIT | MSG_NOSIGNAL);
      if (n > 0) {
        *off += n;
        continue;
      }
      return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
    }
    return true;
  }
  bool rawRecv(void* p, int size, int* off, int* closed) override {
    *closed = 0;
    if (fail_ && fail_->load()) return false;
    while (*off < size) {
      ssize_t n = ::recv(fd_, static_cast<char*>(p) + *off, size - *off, MSG_DONTWAIT);
      if (n > 0) {
        *off += n;
        continue;
      }
      if (n == 0) {
        *closed = 1;
        return true;
      }
      return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
    }
    return true;
  }
  const char* peerName(char* buf, size_t len) override {
    std::snprintf(buf, len, "socketpair fd %d", fd_);
    return buf;
  }

 private:
  int fd_;
  std::atomic<bool>* fail_;
};

tls::Status driveHandshake(tls::Session& s, int timeoutMs = 5000) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
  tls::Status st;
  while ((st = s.handshake()) == tls::Status::InProgress && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return st;
}

// Blocking TLS 1.3 server that ignores the PSK and authenticates with a fresh
// self-signed certificate instead.
bool certificateOnlyServer(int fd) {
  EVP_PKEY* pkey = EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", "P-256");
  X509* cert = X509_new();
  SSL_CTX* ctx = SSL_CTX_new(TLS_server_method());
  bool configured = pkey && cert && ctx;
  if (configured) {
    X509_set_version(cert, 2);
    ASN1_INTEGER_set(X509_get_serialNumber(cert), 1);
    X509_gmtime_adj(X509_getm_notBefore(cert), 0);
    X509_gmtime_adj(X509_getm_notAfter(cert), 3600);
    X509_set_pubkey(cert, pkey);
    X509_NAME* name = X509_get_subject_name(cert);
    X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, reinterpret_cast<const unsigned char*>("not-a-rank"), -1,
                               -1, 0);
    X509_set_issuer_name(cert, name);
    configured = X509_sign(cert, pkey, EVP_sha256()) > 0 && SSL_CTX_use_certificate(ctx, cert) == 1 &&
                 SSL_CTX_use_PrivateKey(ctx, pkey) == 1;
    SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION);
  }
  bool completed = false;
  if (configured) {
    SSL* ssl = SSL_new(ctx);
    SSL_set_fd(ssl, fd);
    completed = SSL_accept(ssl) == 1;
    SSL_free(ssl);
  }
  SSL_CTX_free(ctx);
  X509_free(cert);
  EVP_PKEY_free(pkey);
  return completed;
}

}  // namespace

TEST_F(BootstrapTlsTest, ClientRejectsServerThatSkipsThePsk) {
  int fds[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  auto server = std::async(std::launch::async, [fd = fds[1]]() { return certificateOnlyServer(fd); });
  FdTransport transport(fds[0]);
  {
    auto session = tls::createSession(&transport, /*isServer=*/false);
    ASSERT_NE(session, nullptr);
    EXPECT_EQ(driveHandshake(*session), tls::Status::Error)
        << "a certificate-authenticated server must not satisfy a PSK client";
  }
  ::close(fds[0]);  // unblock the server if it is still waiting
  EXPECT_FALSE(server.get());
  ::close(fds[1]);
}

TEST_F(BootstrapTlsTest, TransportFailureMidHandshakeIsAnErrorNotACrash) {
  int fds[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  std::future<bool> server;
  std::atomic<bool> fail{false};
  FdTransport transport(fds[0], &fail);
  {
    auto session = tls::createSession(&transport, /*isServer=*/false);
    ASSERT_NE(session, nullptr);
    // No server yet, so the first step deterministically sends the ClientHello
    // and then finds nothing to read. Starting the server earlier would let a
    // fast ServerHello complete the handshake inside this call.
    EXPECT_EQ(session->handshake(), tls::Status::InProgress);
    server = std::async(std::launch::async, [fd = fds[1]]() {
      SpecPeer peer(kSecret, /*isServer=*/true);
      return peer.handshake(fd, true);
    });
    fail = true;  // e.g. abort flag raised; the client is not driven in between
    EXPECT_EQ(driveHandshake(*session), tls::Status::Error);
  }
  ::close(fds[0]);
  EXPECT_FALSE(server.get());
  ::close(fds[1]);
}

TEST_F(BootstrapTlsTest, ManySequentialConnectionsReuseTheKey) {
  for (int i = 0; i < 32; i++) {
    const std::string payload = "connection-" + std::to_string(i);
    auto acceptor = startAcceptor();
    goodClient(payload);
    ASSERT_EQ(acceptor.get(), payload) << "connection " << i;
  }
}

#endif  // ROCSHMEM_TLS_BACKEND_OPENSSL3

// ---------------------------------------------------------------------------
// Public API: rocshmem_set_encryption (valid in every build).
// ---------------------------------------------------------------------------
class SetEncryptionTest : public ::testing::Test {
 protected:
  void TearDown() override { tls::setPsk(nullptr); }
};

TEST_F(SetEncryptionTest, NullAndModeNoneSucceedAndDisable) {
  EXPECT_EQ(rocshmem_set_encryption(nullptr), ROCSHMEM_SUCCESS);
  rocshmem_encryption_config_t cfg = ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
  EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_SUCCESS);
  EXPECT_FALSE(tls::enabled());
}

TEST_F(SetEncryptionTest, RejectsUninitializedConfig) {
  rocshmem_encryption_config_t cfg{};
  cfg.mode = ROCSHMEM_ENCRYPTION_MODE_PSK;
  cfg.psk = kSecret;
  EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_ERROR);
  EXPECT_FALSE(tls::enabled());
}

TEST_F(SetEncryptionTest, RejectsMissingOrShortPsk) {
  rocshmem_encryption_config_t cfg = ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
  cfg.mode = ROCSHMEM_ENCRYPTION_MODE_PSK;
  EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_ERROR);
  cfg.psk = "only-31-bytes-long-xxxxxxxxxxxx";
  ASSERT_EQ(std::strlen(cfg.psk), 31u);
  EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_ERROR);
  EXPECT_FALSE(tls::enabled());
}

TEST_F(SetEncryptionTest, EncryptionSupportedFollowsBuildOnHostsWithOpenSsl) {
  // Test hosts have OpenSSL 3 installed, so support is decided by the build
  // option. (Missing runtime libraries are covered by the audit's LD_PRELOAD
  // check; see the security docs.)
  EXPECT_EQ(rocshmem_encryption_supported(),
            tls::available() ? ROCSHMEM_ENCRYPTION_SUPPORTED : ROCSHMEM_ENCRYPTION_NOT_BUILT);
  std::string reason;
  if (!tls::supported(&reason)) {
    EXPECT_FALSE(reason.empty()) << "an unsupported result must explain why";
  }
  // A query has no side effect on the bootstrap mode.
  EXPECT_FALSE(tls::enabled());
}

TEST_F(SetEncryptionTest, RejectsUnknownMode) {
  rocshmem_encryption_config_t cfg = ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
  cfg.mode = 42;
  EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_ERROR);
}

TEST_F(SetEncryptionTest, PskEnablesTlsOnlyWhenBuiltWithTls) {
  rocshmem_encryption_config_t cfg = ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
  cfg.mode = ROCSHMEM_ENCRYPTION_MODE_PSK;
  cfg.psk = kSecret;
  if (tls::available()) {
    EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_SUCCESS);
    EXPECT_TRUE(tls::enabled());
    cfg.mode = ROCSHMEM_ENCRYPTION_MODE_NONE;
    EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_SUCCESS);
    EXPECT_FALSE(tls::enabled());
  } else {
    // Must fail closed, never silently fall back to plaintext.
    EXPECT_EQ(rocshmem_set_encryption(&cfg), ROCSHMEM_ERROR);
    EXPECT_FALSE(tls::enabled());
  }
}
