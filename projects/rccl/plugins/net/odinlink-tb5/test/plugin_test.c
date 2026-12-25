// SPDX-License-Identifier: MIT
/*
 * Host test for the OdinLink net plugin: no driver, no GPU.
 *
 * plugin.c is compiled into this file so its static functions can be driven directly, over an in-memory
 * odl_tb5_stream_* layer below. A stream_send queues one message for the destination stream and a stream_recv returns
 * one whole message, as the driver does. Covers the wire framing, flow control, worker shutdown, receives that outlast
 * the report interval, listen with an unusable port, the boolean env vars, the shared stats file and its exit handler.
 */
#include <odl_tb5/odl_tb5_rccl_stats.h>
/* Keep the plugin's process-wide init off the real /run/odl_tb5. */
#undef ODL_RCCL_STATS_DIR
#undef ODL_RCCL_STATS_PATH
#define ODL_RCCL_STATS_DIR  "/tmp/odl_tb5_plugin_test"
#define ODL_RCCL_STATS_PATH "/tmp/odl_tb5_plugin_test/rccl_stats"

#include "../plugin.c"

static int g_failures;

#define CHECK(cond)                                                                    \
	do {                                                                           \
		if (!(cond)) {                                                         \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                  \
		}                                                                      \
	} while (0)

/* ── Fake odl_tb5 layer ──────────────────────────────────────────────── */

struct odl_tb5_handle {
	int index;
};

struct fake_msg {
	struct fake_msg *next;
	uint8_t src;
	uint32_t len;
	uint8_t data[];
};

static pthread_mutex_t g_fake_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_fake_cv = PTHREAD_COND_INITIALIZER;
static struct fake_msg *g_queue_head[256], *g_queue_tail[256];
static int g_next_stream = 1;
static struct odl_tb5_handle g_fake_handles[ODL_MAX_DEVICES];
static bool g_open_fails[ODL_MAX_DEVICES];
static bool g_link_down[ODL_MAX_DEVICES];
static int g_wait_peer_calls[ODL_MAX_DEVICES];
static bool g_wait_peer_fails[ODL_MAX_DEVICES];
static int g_wait_rx_calls;

int odl_tb5_open(odl_tb5_t *handle, int index)
{
	if (index < 0 || index >= ODL_MAX_DEVICES || g_open_fails[index])
		return -ENODEV;
	g_fake_handles[index].index = index;
	*handle = &g_fake_handles[index];
	return 0;
}

void odl_tb5_close(odl_tb5_t handle)
{
	(void)handle;
}

int odl_tb5_get_link_info(odl_tb5_t handle, struct odl_tb5_link_info *info)
{
	info->state = g_link_down[handle->index] ? ODL_TB5_STATE_HANDSHAKE : ODL_TB5_STATE_READY;
	return 0;
}

/* The driver's wait_peer polls a link that is not READY for up to timeout_ms; counting calls is enough here. */
int odl_tb5_wait_peer(odl_tb5_t handle, int timeout_ms)
{
	(void)timeout_ms;
	g_wait_peer_calls[handle->index]++;
	if (g_wait_peer_fails[handle->index])
		return -EIO;
	return g_link_down[handle->index] ? -ETIMEDOUT : 0;
}

int odl_tb5_stream_open(odl_tb5_t handle, uint8_t filter_id, uint8_t *stream_id_out)
{
	(void)handle;
	(void)filter_id;
	pthread_mutex_lock(&g_fake_mu);
	*stream_id_out = (uint8_t)g_next_stream++;
	pthread_mutex_unlock(&g_fake_mu);
	return 0;
}

int odl_tb5_stream_close(odl_tb5_t handle, uint8_t stream_id)
{
	(void)handle;
	(void)stream_id;
	return 0;
}

static int g_bound_stream = -1, g_bound_peer = -1;

int odl_tb5_stream_bind(odl_tb5_t handle, uint8_t stream_id, uint8_t peer_id)
{
	(void)handle;
	g_bound_stream = stream_id;
	g_bound_peer = peer_id;
	return 0;
}

/* The next g_send_fails sends fail with g_send_fail_rc and queue nothing. */
static int g_send_fails, g_send_fail_rc;

int odl_tb5_stream_send(odl_tb5_t handle, uint8_t stream_id, uint8_t dst_id, const void *data, uint32_t len)
{
	struct fake_msg *m;

	(void)handle;
	pthread_mutex_lock(&g_fake_mu);
	if (g_send_fails > 0) {
		g_send_fails--;
		pthread_mutex_unlock(&g_fake_mu);
		return g_send_fail_rc;
	}
	pthread_mutex_unlock(&g_fake_mu);
	m = malloc(sizeof(*m) + len);
	if (!m || len == 0) {
		free(m);
		return -EINVAL;
	}
	m->next = NULL;
	m->src = stream_id;
	m->len = len;
	memcpy(m->data, data, len);
	pthread_mutex_lock(&g_fake_mu);
	if (g_queue_tail[dst_id])
		g_queue_tail[dst_id]->next = m;
	else
		g_queue_head[dst_id] = m;
	g_queue_tail[dst_id] = m;
	pthread_cond_broadcast(&g_fake_cv);
	pthread_mutex_unlock(&g_fake_mu);
	return 0;
}

static int fake_pop(uint8_t stream_id, void *buf, uint32_t buf_len, uint8_t *src_id, uint32_t *actual_len)
{
	struct fake_msg *m = g_queue_head[stream_id];

	if (!m)
		return -EAGAIN;
	g_queue_head[stream_id] = m->next;
	if (!m->next)
		g_queue_tail[stream_id] = NULL;
	memcpy(buf, m->data, m->len < buf_len ? m->len : buf_len);
	if (src_id)
		*src_id = m->src;
	*actual_len = m->len;
	free(m);
	return 0;
}

int odl_tb5_stream_recv(odl_tb5_t handle, uint8_t stream_id, void *buf, uint32_t buf_len, uint8_t *src_id,
			uint32_t *actual_len)
{
	int ret;

	(void)handle;
	pthread_mutex_lock(&g_fake_mu);
	while ((ret = fake_pop(stream_id, buf, buf_len, src_id, actual_len)) == -EAGAIN)
		pthread_cond_wait(&g_fake_cv, &g_fake_mu);
	pthread_mutex_unlock(&g_fake_mu);
	return ret;
}

int odl_tb5_stream_recv_nowait(odl_tb5_t handle, uint8_t stream_id, void *buf, uint32_t buf_len, uint8_t *src_id,
			       uint32_t *actual_len)
{
	int ret;

	(void)handle;
	pthread_mutex_lock(&g_fake_mu);
	ret = fake_pop(stream_id, buf, buf_len, src_id, actual_len);
	pthread_mutex_unlock(&g_fake_mu);
	return ret;
}

int odl_tb5_stream_wait_rx(odl_tb5_t handle, uint8_t stream_id, uint32_t timeout_ms)
{
	struct timespec until;
	int ret = 0;

	(void)handle;
	clock_gettime(CLOCK_REALTIME, &until);
	until.tv_sec += timeout_ms / 1000;
	until.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
	if (until.tv_nsec >= 1000000000L) {
		until.tv_sec++;
		until.tv_nsec -= 1000000000L;
	}
	pthread_mutex_lock(&g_fake_mu);
	g_wait_rx_calls++;
	while (!g_queue_head[stream_id] && ret == 0)
		ret = pthread_cond_timedwait(&g_fake_cv, &g_fake_mu, &until);
	pthread_mutex_unlock(&g_fake_mu);
	return g_queue_head[stream_id] ? 0 : -ETIMEDOUT;
}

static int queued(uint8_t stream_id)
{
	int n = 0;

	pthread_mutex_lock(&g_fake_mu);
	for (struct fake_msg *m = g_queue_head[stream_id]; m; m = m->next)
		n++;
	pthread_mutex_unlock(&g_fake_mu);
	return n;
}

/* A send/recv comm pair on two fresh streams, without workers. */
static void make_pair(struct odl_comm *s, struct odl_comm *r)
{
	memset(s, 0, sizeof(*s));
	memset(r, 0, sizeof(*r));
	odl_tb5_stream_open(&g_fake_handles[0], 0, &s->stream_id);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &r->stream_id);
	s->handle = r->handle = &g_fake_handles[0];
	s->is_send = true;
	s->dst_id = r->stream_id;
	r->dst_id = r->peer_stream = s->stream_id;
	s->peer_stream = r->stream_id;
}

static uint64_t now_ms(void)
{
	return mono_ns() / 1000000ULL;
}

/* ── Framing ──────────────────────────────────────────────────────────── */

static void test_framing_round_trip(void)
{
	/* Size and the number of stream messages it must take: one, unless it needs the 4-byte size header (0 bytes,
	 * 4 bytes, or more than one chunk), which then precedes the payload chunks. */
	const struct {
		uint32_t size;
		int msgs;
	} cases[] = {{0, 1}, {1, 1}, {3, 1}, {4, 2}, {5, 1}, {8, 1}, {4095, 1}, {ODL_ACK_MIN_MESSAGE, 1},
		     {ODL_ACK_MIN_MESSAGE + 1, 1}, {ODL_WIRE_CHUNK_BYTES, 1}, {ODL_WIRE_CHUNK_BYTES + 1, 3},
		     {2 * ODL_WIRE_CHUNK_BYTES + 5, 4}};
	struct odl_comm s, r;
	uint8_t *in = malloc(2 * ODL_WIRE_CHUNK_BYTES + 16), *out = malloc(2 * ODL_WIRE_CHUNK_BYTES + 16);

	make_pair(&s, &r);
	for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
		uint32_t n = cases[k].size, wire = 1234;
		int expect_msgs = cases[k].msgs;

		for (uint32_t i = 0; i < n; i++)
			in[i] = (uint8_t)(i * 7 + k);
		memset(out, 0, n + 8);
		CHECK(send_msg(&s, in, (int)n) == 0);
		CHECK(queued(r.stream_id) == expect_msgs);
		CHECK(recv_msg(&r, out, (int)n, &wire) == (int)n);
		CHECK(wire == n);
		CHECK(memcmp(in, out, n) == 0);
		CHECK(queued(r.stream_id) == 0);
	}
	free(in);
	free(out);
}

/* An oversized send is drained and the stream stays in step. */
static void test_framing_oversize(void)
{
	struct odl_comm s, r;
	uint8_t *in = calloc(1, ODL_WIRE_CHUNK_BYTES + 1), out[100];
	uint32_t wire = 0;

	make_pair(&s, &r);
	CHECK(send_msg(&s, in, 1000) == 0);
	CHECK(send_msg(&s, in, ODL_WIRE_CHUNK_BYTES + 1) == 0);
	in[0] = 42;
	CHECK(send_msg(&s, in, 10) == 0);
	CHECK(recv_msg(&r, out, sizeof(out), &wire) == -EMSGSIZE);
	CHECK(wire == 1000);
	CHECK(recv_msg(&r, out, sizeof(out), &wire) == -EMSGSIZE);
	CHECK(wire == ODL_WIRE_CHUNK_BYTES + 1);
	CHECK(recv_msg(&r, out, sizeof(out), &wire) == 10);
	CHECK(out[0] == 42 && wire == 10);
	free(in);
}

/* ── Flow control ─────────────────────────────────────────────────────── */

/* Sends at or below ODL_ACK_MIN_MESSAGE are not counted: the inline send path never counts them, so the receiver must
 * not either, or the two windows drift apart. */
static void test_flow_control_threshold(void)
{
	struct odl_comm s, r;

	make_pair(&s, &r);
	flow_control(&r, ODL_ACK_MIN_MESSAGE);
	flow_control(&s, ODL_ACK_MIN_MESSAGE);
	CHECK(r.ack_bytes == 0 && s.ack_bytes == 0);
	/* A receiver that counted them would ACK within two windows; nothing may arrive for the sender. */
	for (int i = 0; i < 2 * ODL_ACK_WINDOW_BYTES / ODL_ACK_MIN_MESSAGE; i++)
		flow_control(&r, ODL_ACK_MIN_MESSAGE);
	CHECK(r.ack_bytes == 0);
	CHECK(queued(s.stream_id) == 0);
	flow_control(&r, ODL_ACK_MIN_MESSAGE + 1);
	CHECK(r.ack_bytes == ODL_ACK_MIN_MESSAGE + 1);
}

/* The receiver ACKs once per window and the sender, counting the same bytes, waits for exactly that ACK. */
static void test_flow_control_window(void)
{
	const uint32_t size = 1024 * 1024;
	const int per_window = ODL_ACK_WINDOW_BYTES / size;
	struct odl_comm s, r;

	make_pair(&s, &r);
	for (int w = 0; w < 3; w++) {
		for (int i = 0; i < per_window; i++) {
			CHECK(queued(s.stream_id) == 0);
			flow_control(&r, size);
		}
		CHECK(queued(s.stream_id) == 1);
		CHECK(r.ack_bytes == 0);
		for (int i = 0; i < per_window; i++)
			flow_control(&s, size);
		CHECK(queued(s.stream_id) == 0);
		CHECK(s.ack_bytes == 0);
	}
}

static void fail_sends(int n, int rc)
{
	pthread_mutex_lock(&g_fake_mu);
	g_send_fails = n;
	g_send_fail_rc = rc;
	pthread_mutex_unlock(&g_fake_mu);
}

/* An ACK send that finds no free frame is sent again rather than dropped, since the sender waits for it; any other
 * error is returned, and so is shutdown while retrying. */
static void test_ack_send_retries(void)
{
	const uint32_t size = 1024 * 1024;
	const int per_window = ODL_ACK_WINDOW_BYTES / size;
	struct odl_comm s, r;

	make_pair(&s, &r);
	for (int i = 0; i < per_window - 1; i++)
		CHECK(flow_control(&r, size) == 0);
	fail_sends(3, -ETIMEDOUT);
	CHECK(flow_control(&r, size) == 0);
	CHECK(queued(s.stream_id) == 1);
	for (int i = 0; i < per_window; i++)
		CHECK(flow_control(&s, size) == 0);
	CHECK(queued(s.stream_id) == 0);

	for (int i = 0; i < per_window - 1; i++)
		flow_control(&r, size);
	fail_sends(1, -EIO);
	CHECK(flow_control(&r, size) == -EIO);
	CHECK(queued(s.stream_id) == 0);

	for (int i = 0; i < per_window - 1; i++)
		flow_control(&r, size);
	fail_sends(1000, -ETIMEDOUT);
	r.shutdown = true;
	CHECK(flow_control(&r, size) == -ECANCELED);
	CHECK(queued(s.stream_id) == 0);
	fail_sends(0, 0);
}

/* A receive whose ACK cannot be sent fails, so RCCL sees an error instead of both ends waiting. */
static void test_failed_ack_fails_receive(void)
{
	const int size = 1024 * 1024, n = ODL_ACK_WINDOW_BYTES / size;
	struct odl_comm *r;
	uint8_t s_stream, *in = calloc(1, size), *out[ODL_ACK_WINDOW_BYTES / (1024 * 1024)];
	void *req[ODL_ACK_WINDOW_BYTES / (1024 * 1024)];

	odl_tb5_stream_open(&g_fake_handles[0], 0, &s_stream);
	r = comm_new(&g_fake_handles[0], -1, 0, s_stream, false, false);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &r->stream_id);
	for (int i = 0; i < n; i++)
		CHECK(odl_tb5_stream_send(&g_fake_handles[0], s_stream, r->stream_id, in, size) == 0);
	fail_sends(1, -EIO);
	for (int i = 0; i < n; i++) {
		out[i] = malloc(size);
		CHECK(odl_irecv(r, 1, (void *[]){out[i]}, (int[]){size}, (int[]){0}, (void *[]){NULL}, &req[i]) ==
		      ncclSuccess);
	}
	for (int i = 0; i < n; i++) {
		int done = 0, got = -1;
		ncclResult_t rc = ncclSuccess;

		while (!done)
			rc = odl_test(req[i], &done, &got);
		/* The window's last receive is the one that ACKs */
		CHECK(rc == (i == n - 1 ? ncclSystemError : ncclSuccess));
		CHECK(got == (i == n - 1 ? 0 : size));
		free(out[i]);
	}
	CHECK(queued(s_stream) == 0);
	fail_sends(0, 0);
	comm_free(r);
	free(in);
}

/* An inline isend of ODL_ACK_MIN_MESSAGE bytes leaves the sender's window untouched, matching the receiver. */
static void test_inline_send_is_not_counted(void)
{
	struct odl_comm *s;
	uint8_t r_stream, *buf = calloc(1, ODL_ACK_MIN_MESSAGE);
	void *req = NULL;
	int done = 0, size = 0;

	odl_tb5_stream_open(&g_fake_handles[0], 0, &r_stream);
	s = comm_new(&g_fake_handles[0], -1, 0, r_stream, true, false);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &s->stream_id);
	CHECK(odl_isend(s, buf, ODL_ACK_MIN_MESSAGE, 0, NULL, &req) == ncclSuccess);
	while (!done)
		CHECK(odl_test(req, &done, &size) == ncclSuccess);
	CHECK(size == ODL_ACK_MIN_MESSAGE);
	CHECK(s->ack_bytes == 0);
	CHECK(queued(r_stream) == 1);

	/* With ODL_TB5_INLINE_SEND_MAX raised, a larger send still goes through the worker, which counts it. */
	g_inline_send_max = 2 * ODL_ACK_MIN_MESSAGE;
	buf = realloc(buf, 2 * ODL_ACK_MIN_MESSAGE);
	done = 0;
	CHECK(odl_isend(s, buf, 2 * ODL_ACK_MIN_MESSAGE, 0, NULL, &req) == ncclSuccess);
	while (!done)
		CHECK(odl_test(req, &done, &size) == ncclSuccess);
	CHECK(s->ack_bytes == 2 * ODL_ACK_MIN_MESSAGE);
	g_inline_send_max = -1;
	comm_free(s);
	free(buf);
}

/* ── Receive waits and shutdown ───────────────────────────────────────── */

struct delayed_send {
	uint8_t src, dst;
	int delay_ms;
	uint32_t len;
};

static void *delayed_send_fn(void *arg)
{
	struct delayed_send *d = arg;
	uint8_t buf[64] = {7};

	usleep((useconds_t)d->delay_ms * 1000);
	odl_tb5_stream_send(&g_fake_handles[0], d->src, d->dst, buf, d->len);
	return NULL;
}

/* A peer that is later than the report interval is waited for, not failed. */
static void test_receive_outlasts_report_interval(void)
{
	uint32_t saved = g_recv_timeout_ms;
	struct odl_comm *r;
	uint8_t s_stream, buf[64];
	struct delayed_send d;
	pthread_t t;
	void *req = NULL;
	int done = 0, size = -1;
	int *sizes = (int[]){sizeof(buf)};
	void **data = (void *[]){buf};

	g_recv_timeout_ms = 50;
	odl_tb5_stream_open(&g_fake_handles[0], 0, &s_stream);
	r = comm_new(&g_fake_handles[0], -1, 0, s_stream, false, false);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &r->stream_id);
	CHECK(odl_irecv(r, 1, data, sizes, (int[]){0}, (void *[]){NULL}, &req) == ncclSuccess);
	d = (struct delayed_send){s_stream, r->stream_id, 400, 16};
	pthread_create(&t, NULL, delayed_send_fn, &d);
	while (!done) {
		CHECK(odl_test(req, &done, &size) == ncclSuccess);
		usleep(1000);
	}
	CHECK(size == 16);
	pthread_join(t, NULL);
	comm_free(r);
	g_recv_timeout_ms = saved;
}

/* On shutdown the worker stops after the job in flight, which notices within a poll, and fails the queued jobs
 * instead of waiting on each. */
static void test_shutdown_fails_queued_jobs(void)
{
	uint32_t saved = g_recv_timeout_ms;
	struct odl_comm *r;
	uint8_t buf[3][16];
	void *req[3];
	uint64_t t0;
	int calls;

	g_recv_timeout_ms = 30000;
	r = comm_new(&g_fake_handles[0], -1, 0, 0, false, false);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &r->stream_id);
	for (int i = 0; i < 3; i++)
		CHECK(odl_irecv(r, 1, (void *[]){buf[i]}, (int[]){16}, (int[]){0}, (void *[]){NULL}, &req[i]) ==
		      ncclSuccess);
	usleep(50 * 1000);
	t0 = now_ms();
	pthread_mutex_lock(&r->mu);
	__atomic_store_n(&r->shutdown, true, __ATOMIC_RELEASE);
	pthread_cond_broadcast(&r->cv);
	pthread_mutex_unlock(&r->mu);
	pthread_mutex_lock(&g_fake_mu);
	calls = g_wait_rx_calls;
	pthread_mutex_unlock(&g_fake_mu);
	pthread_join(r->worker, NULL);
	CHECK(now_ms() - t0 < 2 * ODL_RECV_POLL_MS + 500);
	/* Only the receive in flight may still wait (once, to see the shutdown); the queued ones never start. */
	CHECK(g_wait_rx_calls - calls <= 1);
	for (int i = 0; i < 3; i++) {
		struct odl_request *q = req[i];
		CHECK(atomic_load(&q->done));
		CHECK(q->size == -1);
	}
	pthread_cond_destroy(&r->cv);
	pthread_mutex_destroy(&r->mu);
	free(r);
	g_recv_timeout_ms = saved;
}

/* ── Listen ───────────────────────────────────────────────────────────── */

static void set_ports(int n)
{
	memset(g_ports, 0, sizeof(g_ports));
	for (int i = 0; i < n; i++) {
		g_ports[i].dev_index = i;
		g_ports[i].local_uuid[0] = 1;
		g_ports[i].peer_uuid[0] = (uint8_t)(10 + i);
		g_ports[i].guid = (uint64_t)(100 + i);
	}
	g_num_devices = n;
}

/* A port that cannot be opened, or whose link is no longer READY, is skipped; listen fails only when none works. A
 * port that is not READY is skipped before device_acquire, which would wait for its peer holding g_port_lock. */
static void test_listen_skips_unusable_port(void)
{
	uint8_t handle_buf[NCCL_NET_HANDLE_MAXSIZE];
	struct odl_handle *wire = (struct odl_handle *)handle_buf;
	void *l = NULL;

	unsetenv(ODL_FORCE_DEV_ENV);
	g_virtual_single_dev = 1;
	set_ports(3);
	g_open_fails[1] = true;
	CHECK(odl_listen(0, handle_buf, &l) == ncclSuccess);
	CHECK(wire->nports == 2);
	CHECK(wire->ports[0].peer_tag == uuid_tag(g_ports[0].peer_uuid));
	CHECK(wire->ports[1].peer_tag == uuid_tag(g_ports[2].peer_uuid));
	odl_closeListen(l);
	g_open_fails[1] = false;

	g_link_down[2] = true;
	memset(g_wait_peer_calls, 0, sizeof(g_wait_peer_calls));
	l = NULL;
	CHECK(odl_listen(0, handle_buf, &l) == ncclSuccess);
	CHECK(wire->nports == 2);
	CHECK(wire->ports[1].peer_tag == uuid_tag(g_ports[1].peer_uuid));
	CHECK(g_wait_peer_calls[2] == 0);
	odl_closeListen(l);
	g_link_down[2] = false;

	/* READY, but device_acquire fails on it. */
	g_wait_peer_fails[0] = true;
	l = NULL;
	CHECK(odl_listen(0, handle_buf, &l) == ncclSuccess);
	CHECK(wire->nports == 2);
	CHECK(wire->ports[0].peer_tag == uuid_tag(g_ports[1].peer_uuid));
	odl_closeListen(l);
	g_wait_peer_fails[0] = false;

	g_open_fails[0] = g_open_fails[1] = g_open_fails[2] = true;
	l = NULL;
	CHECK(odl_listen(0, handle_buf, &l) == ncclSystemError);
	CHECK(l == NULL);
	g_open_fails[0] = g_open_fails[1] = g_open_fails[2] = false;
	set_ports(0);
}

/* accept takes only a CONNECT that echoes the listen handle's nonce, and binds the recvComm to the stream the frame
 * came from, not to anything the message claims. */
static void test_accept_checks_nonce(void)
{
	uint8_t handle_buf[NCCL_NET_HANDLE_MAXSIZE];
	struct odl_handle *wire = (struct odl_handle *)handle_buf;
	struct odl_connect_msg forged = { .magic = ODL_CONNECT_MAGIC, .version = ODL_HANDLE_VERSION };
	struct odl_connect_msg real = forged;
	uint8_t intruder, sender, listen_stream;
	struct odl_comm *rc = NULL;
	void *l = NULL;

	unsetenv(ODL_FORCE_DEV_ENV);
	g_virtual_single_dev = 1;
	set_ports(1);
	CHECK(odl_listen(0, handle_buf, &l) == ncclSuccess);
	CHECK(wire->nports == 1);
	listen_stream = wire->ports[0].stream_id;
	odl_tb5_stream_open(&g_fake_handles[0], 0, &intruder);
	odl_tb5_stream_open(&g_fake_handles[0], 0, &sender);

	forged.nonce = wire->nonce + 1;
	real.nonce = wire->nonce;
	CHECK(odl_tb5_stream_send(&g_fake_handles[0], intruder, listen_stream, &forged, sizeof(forged)) == 0);
	CHECK(odl_tb5_stream_send(&g_fake_handles[0], sender, listen_stream, &real, sizeof(real)) == 0);

	g_bound_stream = g_bound_peer = -1;
	for (int i = 0; i < 1000 && !rc; i++) {
		CHECK(odl_accept(l, (void **)&rc) == ncclSuccess);
		if (!rc)
			usleep(1000);
	}
	CHECK(rc != NULL);
	if (rc) {
		CHECK(rc->dst_id == sender);
		CHECK(g_bound_stream == listen_stream && g_bound_peer == sender);
		odl_closeRecv(rc);
	}
	odl_closeListen(l);
	set_ports(0);
}

/* ── Env flags ────────────────────────────────────────────────────────── */

static void test_bool_env_vars(void)
{
	setenv(ODL_PROFILE_ENV, "off", 1);
	setenv(ODL_VIRTUAL_DEV_ENV, "false", 1);
	odl_init_once();
	CHECK(g_profile == 0);
	CHECK(g_virtual_single_dev == 0);

	setenv(ODL_PROFILE_ENV, "1", 1);
	unsetenv(ODL_VIRTUAL_DEV_ENV);
	odl_init_once();
	CHECK(g_profile == 1);
	CHECK(g_virtual_single_dev == 1);

	unsetenv(ODL_PROFILE_ENV);
	odl_init_once();
	CHECK(g_profile == 0);
	stats_cleanup();
}

/* ── Stats file ───────────────────────────────────────────────────────── */

/* A second process attaches to the counters of the first instead of truncating and zeroing them. */
static void test_stats_shared_between_processes(void)
{
	char dir[] = "/tmp/odl_tb5_stats_XXXXXX";
	char path[128], link_path[128];
	struct odl_rccl_stats *a, *b;
	struct stat st;
	int fa = -1, fb = -1, fl = -1;

	CHECK(mkdtemp(dir) != NULL);
	snprintf(path, sizeof(path), "%s/rccl_stats", dir);
	a = stats_attach(dir, path, &fa);
	CHECK(a != NULL);
	if (!a)
		return;
	CHECK(a->magic == ODL_RCCL_STATS_MAGIC && a->active == 1);
	a->tx_bytes = 12345;
	b = stats_attach(dir, path, &fb);
	CHECK(b != NULL);
	if (b) {
		CHECK(b->tx_bytes == 12345);
		CHECK(a->active == 2);
		CHECK(stat(path, &st) == 0 && (size_t)st.st_size == sizeof(*a));
		/* What the exit handler leaves for a second process: out of active, the page still mapped. */
		__atomic_sub_fetch(&b->active, 1, __ATOMIC_RELEASE);
		munmap(b, sizeof(*b));
		close(fb);
	}
	CHECK(a->active == 1);
	munmap(a, sizeof(*a));
	close(fa);

	/* A symlink in place of the file is refused, and its target is left alone. */
	snprintf(link_path, sizeof(link_path), "%s/link", dir);
	CHECK(symlink(path, link_path) == 0);
	CHECK(stats_attach(dir, link_path, &fl) == NULL);
	CHECK(stat(path, &st) == 0 && (size_t)st.st_size == sizeof(*a));

	unlink(link_path);
	unlink(path);
	rmdir(dir);
}

/* The exit handler takes the process out of active once and leaves the page mapped, so a worker or inline send that
 * finishes a transfer during exit() can still update the counters. */
static void test_stats_survive_exit_handler(void)
{
	char dir[] = "/tmp/odl_tb5_stats_XXXXXX";
	char path[128];
	struct odl_rccl_stats *saved = g_stats;
	int saved_fd = g_stats_fd;

	CHECK(mkdtemp(dir) != NULL);
	snprintf(path, sizeof(path), "%s/rccl_stats", dir);
	g_stats = stats_attach(dir, path, &g_stats_fd);
	CHECK(g_stats != NULL);
	if (g_stats) {
		struct odl_rccl_stats *s = g_stats;

		stats_cleanup();
		CHECK(g_stats == s);
		CHECK(s->active == 0);
		stats_tx(5);
		stats_rx(7);
		CHECK(s->tx_bytes == 5 && s->rx_bytes == 7);
		stats_cleanup();
		CHECK(s->active == 0);
		munmap(s, sizeof(*s));
	}
	unlink(path);
	rmdir(dir);
	g_stats = saved;
	g_stats_fd = saved_fd;
}

int main(void)
{
	odl_tb5_t h;

	odl_tb5_open(&h, 0);
	test_framing_round_trip();
	test_framing_oversize();
	test_flow_control_threshold();
	test_flow_control_window();
	test_ack_send_retries();
	test_failed_ack_fails_receive();
	test_inline_send_is_not_counted();
	test_receive_outlasts_report_interval();
	test_shutdown_fails_queued_jobs();
	test_listen_skips_unusable_port();
	test_accept_checks_nonce();
	test_bool_env_vars();
	test_stats_shared_between_processes();
	test_stats_survive_exit_handler();
	if (g_failures)
		fprintf(stderr, "%d check(s) failed\n", g_failures);
	else
		printf("odl_tb5 plugin host test: all checks passed\n");
	return g_failures ? 1 : 0;
}
