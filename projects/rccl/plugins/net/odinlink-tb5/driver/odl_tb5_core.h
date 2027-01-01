/* SPDX-License-Identifier: MIT */
/*
 * OdinLink Thunderbolt 5 - Internal Kernel Header
 *
 * Shared across the source files that compose odl_tb5.ko:
 *   odl_tb5_service.c   - Thunderbolt service probe / remove
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA frame pool, TX/RX workers
 *   odl_tb5_chardev.c   - Character device (stream ioctl interface)
 *   odl_tb5_proto.c     - OdinLink login/logout handshake protocol
 */
#ifndef ODL_TB5_CORE_H
#define ODL_TB5_CORE_H

#include <linux/module.h>
#include <linux/thunderbolt.h>
#include <linux/cdev.h>
#include <linux/wait.h>
#include <linux/atomic.h>
#include <linux/mutex.h>
#include <linux/hrtimer.h>
#include <linux/spinlock.h>
#include <linux/workqueue.h>
#include <linux/list.h>
#include <linux/device.h>
#include <linux/idr.h>
#include <linux/hashtable.h>
#include <linux/kref.h>
#include <linux/version.h>

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 4, 0)
#define class_create_compat(name) class_create(THIS_MODULE, (name))
#else
#define class_create_compat(name) class_create((name))
#endif

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 8, 0)
static inline void hrtimer_setup(struct hrtimer *timer,
				 enum hrtimer_restart (*fn)(struct hrtimer *),
				 clockid_t clock, enum hrtimer_mode mode)
{
	hrtimer_init(timer, clock, mode);
	timer->function = fn;
}
#endif

#include "uapi/odl_tb5_uapi.h"

/* ── DMA control protocol (kernel-internal, stream 0) ───────────────── */

#define ODL_TB5_DMA_MAGIC	0x4F444C35
#define ODL_TB5_DMA_PING	1
#define ODL_TB5_DMA_PONG	2
#define ODL_TB5_DMA_VERIFY_DONE 3

struct odl_tb5_dma_hdr {
	__le32	magic;
	__le32	type;
	__le32	reserved[2];
};

/* ── Stream header (on-wire, 5 bytes at start of every DMA frame) ──── */

struct odl_tb5_stream_hdr {
	__u8   src_id;
	__u8   dst_id;
	__u8   flags;
	__le16 payload_len;
} __packed;

/* ── DMA frame pool (replaces old double-buffer scheme) ─────────────── */

#define ODL_TB5_FRAME_POOL_SIZE		1024
#define ODL_TB5_TX_POOL_RESERVE		64  /* keep free for RX repost */
#define ODL_TB5_POLL_INTERVAL_NS	(10 * 1000)  /* 10 us */

/* ── SG batch buffer pool (throughput mode) ──────────────────────────── */

#define ODL_TB5_BATCH_BUF_SIZE		(256 * 1024)
#define ODL_TB5_BATCH_FRAMES		(ODL_TB5_BATCH_BUF_SIZE / ODL_TB5_FRAME_SIZE)
#define ODL_TB5_BATCH_BUF_COUNT		8
#define ODL_TB5_THROUGHPUT_THRESH	65536	/* bytes: msg > 64KB → throughput */
#define ODL_TB5_MODE_HYSTERESIS		4	/* consecutive low polls to downshift */

/* RX messages are assembled from preallocated, virtually contiguous chunks.
 * The DMA callback must never allocate high-order memory. */
#define ODL_TB5_RX_CHUNK_SIZE		(64 * 1024)
#define ODL_TB5_RX_POOL_MB_DEFAULT	64
#define ODL_TB5_RX_POOL_MB_MIN		4
#define ODL_TB5_RX_POOL_MB_MAX		1024

struct odl_tb5_frame_slot {
	void			*virt;
	dma_addr_t		phys;
	struct ring_frame	frame;
	struct odl_tb5_tx_msg	*tx_msg;
	int			slot_idx;
	bool			in_use;
};

struct odl_tb5_frame_pool {
	struct odl_tb5_frame_slot *slots;
	unsigned long		*bitmap;
	spinlock_t		lock;
	int			size;
	int			free_count;
	wait_queue_head_t	avail_waitq;
};

/* ── SG batch buffer (contiguous DMA region for throughput mode) ──────── */

struct odl_tb5_batch_buf {
	void			*virt;
	dma_addr_t		phys;
	struct ring_frame	frames[ODL_TB5_BATCH_FRAMES];
	struct odl_tb5_tx_msg	*tx_msg;
	atomic_t		frames_pending;
	int			total_frames;
	struct list_head	list;
	bool			in_use;
};

struct odl_tb5_batch_pool {
	struct odl_tb5_batch_buf bufs[ODL_TB5_BATCH_BUF_COUNT];
	struct list_head	free_list;
	spinlock_t		lock;
	int			free_count;
	wait_queue_head_t	avail_waitq;
};

enum odl_tb5_tx_mode {
	ODL_TB5_TX_LATENCY    = 0,
	ODL_TB5_TX_THROUGHPUT = 1,
};

/* ── Per-stream TX/RX queue entries ──────────────────────────────────── */

struct odl_tb5_tx_msg {
	struct list_head	list;
	u8			dst_id;
	void			*data;
	size_t			len;
	size_t			sent;
	atomic_t		frames_pending;
	bool			done;
	struct odl_tb5_stream	*stream;
};

struct odl_tb5_rx_chunk {
	struct list_head	list;
	void			*data;
	size_t			len;
};

struct odl_tb5_rx_msg {
	struct list_head	list;
	struct list_head	chunks;
	struct odl_tb5_rx_chunk *tail;
	u8			src_id;
	u8			flags;
	size_t			len;
	unsigned int		chunk_count;
};

struct odl_tb5_rx_pool {
	void			*storage;
	struct odl_tb5_rx_chunk	*chunks;
	struct odl_tb5_rx_msg	*msgs;
	struct list_head	free_chunks;
	struct list_head	free_msgs;
	spinlock_t		lock;
	unsigned int		chunk_count;
	unsigned int		msg_count;
	unsigned int		free_chunk_count;
	unsigned int		free_msg_count;
	unsigned int		min_free_chunks;
	atomic64_t		exhaustions;
};

/* ── Per-stream state ────────────────────────────────────────────────── */

struct odl_tb5_stream {
	u8			id;
	struct odl_tb5_device	*dev;
	struct odl_tb5_file_ctx	*owner;
	struct list_head	owner_list;
	int			peer_id;	/* bound peer stream, or -1 */

	struct list_head	tx_queue;
	spinlock_t		tx_lock;
	int			tx_queue_len;
	int			tx_queue_max;
	atomic_t		tx_completed;
	atomic_t		tx_in_flight;
	wait_queue_head_t	tx_waitq;

	struct list_head	rx_queue;
	spinlock_t		rx_lock;
	int			rx_queue_len;
	int			rx_queue_max;
	atomic_t		rx_complete;
	atomic64_t		rx_drops;	/* IRQ-context queue overflow drops */
	wait_queue_head_t	rx_waitq;

	/* RX message assembly uses only buffers reserved at device setup. */
	struct odl_tb5_rx_msg	*rx_asm_msg;
	u8			rx_asm_src_id;
	bool			rx_asm_dropping;
	atomic_t		rx_error;

	/* One reference for the stream table, dropped when the stream is
	 * destroyed, plus one per lookup and per in-flight TX message. */
	struct kref		refcount;
	struct hlist_node	node;
	struct rcu_head		rcu;
};

/* ── Per-fd context (crash-safe auto-cleanup) ────────────────────────── */

struct odl_tb5_file_ctx {
	struct odl_tb5_device	*dev;
	struct list_head	streams;
	spinlock_t		lock;
};

/* ── DMA buffer (legacy double-buffer) ────────────────────────────────── */

struct odl_tb5_dma_buf {
	void		*virt;
	dma_addr_t	phys;
	size_t		size;
};

/* ── NHI ring context (shared TX or RX ring) ─────────────────────────── */

struct odl_tb5_ring_ctx {
	struct tb_ring		*ring;
	struct ring_frame	*frames;
	int			ring_size;
	bool			started;

	spinlock_t		lock;
	atomic_t		completed;
	atomic_t		submitted;
	wait_queue_head_t	waitq;

	/* Legacy double-buffer fields (kept for proto layer compat) */
	struct odl_tb5_dma_buf	bufs[ODL_TB5_NUM_BUFFERS];
	int			front;
	int			back;
	int			posted_buf;
	bool			frames_posted;
	bool			swapped_since_post;
};

/* ── Main device structure ───────────────────────────────────────────── */

struct odl_tb5_device {
	struct tb_service	*svc;
	struct tb_xdomain	*xd;
	int			local_tx_hopid;
	int			remote_tx_hopid;

	struct odl_tb5_ring_ctx	tx;
	struct odl_tb5_ring_ctx	rx;

	/* Login/logout handshake */
	struct delayed_work	login_work;
	struct work_struct	connect_work;
	struct work_struct	restart_work;
	int			login_retries;
	bool			login_sent;
	bool			login_received;
	int			stale_remote_tx_hopid;

	/* DMA verification (ping/pong) */
	struct work_struct	verify_work;
	struct work_struct	ctrl_reply_work;
	struct hrtimer		rx_poll_timer;
	wait_queue_head_t	verify_waitq;
	bool			pong_received;
	bool			peer_verify_done;
	int			verify_rx_type;

	/* Connection state */
	enum odl_tb5_conn_state	state;
	struct mutex		state_lock;

	/* Character device */
	struct cdev		*cdev;
	dev_t			devt;
	struct device		*dev;
	int			index;
	atomic_t		open_count;

	/* Stream management */
	DECLARE_HASHTABLE(streams, 8);
	struct ida		stream_ida;
	struct mutex		stream_lock;

	/* DMA frame pool */
	struct odl_tb5_frame_pool frame_pool;

	/* SG batch buffer pool (throughput mode) */
	struct odl_tb5_batch_pool batch_pool;

	/* Non-DMA RX message assembly pool */
	struct odl_tb5_rx_pool	rx_pool;
	struct {
		enum odl_tb5_tx_mode	mode;
		unsigned int		consecutive_low;
		unsigned int		high_watermark;
		unsigned int		low_watermark;
	} tx_adaptive;

	/* TX drain worker */
	struct work_struct	tx_drain_work;

	/* The RX ring runs in poll mode: its interrupt and the poll timer queue
	 * rx_reap_work, and a NOWAIT stream receive reaps inline. rx_reap_lock
	 * keeps frames handed to the stream assembler in ring order. */
	struct work_struct	rx_reap_work;
	struct mutex		rx_reap_lock;

	/* RX repost tracking */
	atomic_t		rx_posted;
	int			rx_target;

	struct list_head	list;

    /* Cleanup synchronization — set to true when remove begins.
     * Used by callbacks for early exit during module unload,
     * preventing use-after-free after the device memory is released. */
	atomic_t			removing;

	/* Held by probe until remove, and by every open file. The rings, pools
	 * and DMA buffers are freed with the last reference, so a file that
	 * outlives the device never touches freed memory. */
	struct kref		kref;
};

extern struct list_head odl_tb5_devices_list;
extern struct mutex     odl_tb5_devices_lock;
extern unsigned int     odl_ring_size;
extern unsigned int     odl_rx_pool_mb;

/* ── Service lifecycle ───────────────────────────────────────────────── */

int  odl_tb5_service_init(void);
void odl_tb5_service_exit(void);
void odl_tb5_dev_put(struct odl_tb5_device *dev);

/* ── Ring allocation (NHI level) ─────────────────────────────────────── */

int  odl_tb5_rings_alloc(struct odl_tb5_device *dev);
void odl_tb5_rings_free(struct odl_tb5_device *dev);
int  odl_tb5_rings_start(struct odl_tb5_device *dev);
void odl_tb5_rings_stop(struct odl_tb5_device *dev);
void odl_tb5_rings_reset(struct odl_tb5_device *dev);

/* ── DMA frame pool ──────────────────────────────────────────────────── */

int  odl_tb5_frame_pool_alloc(struct odl_tb5_device *dev);
void odl_tb5_frame_pool_free(struct odl_tb5_device *dev);
struct odl_tb5_frame_slot *odl_tb5_frame_pool_get(struct odl_tb5_frame_pool *pool);
void odl_tb5_frame_pool_put(struct odl_tb5_frame_pool *pool,
			    struct odl_tb5_frame_slot *slot);
int  odl_tb5_frame_pool_get_batch(struct odl_tb5_frame_pool *pool,
				  struct odl_tb5_frame_slot **slots,
				  int requested);

/* ── SG batch buffer pool ────────────────────────────────────────────── */

int  odl_tb5_batch_pool_alloc(struct odl_tb5_device *dev);
void odl_tb5_batch_pool_free(struct odl_tb5_device *dev);
struct odl_tb5_batch_buf *odl_tb5_batch_pool_get(
				struct odl_tb5_batch_pool *pool);
void odl_tb5_batch_pool_put(struct odl_tb5_batch_pool *pool,
			    struct odl_tb5_batch_buf *buf);

/* ── RX message assembly pool ───────────────────────────────────────── */

int  odl_tb5_rx_pool_alloc(struct odl_tb5_device *dev);
void odl_tb5_rx_pool_free(struct odl_tb5_device *dev);

/* ── Legacy DMA buffer management (kept for proto layer) ─────────────── */

int  odl_tb5_dma_bufs_alloc(struct odl_tb5_device *dev);
void odl_tb5_dma_bufs_free(struct odl_tb5_device *dev);

/* ── Legacy submit (kept for proto layer direct ring access) ─────────── */

int  odl_tb5_submit_tx(struct odl_tb5_device *dev,
		       size_t offset, size_t len, bool ctrl);
int  odl_tb5_submit_rx(struct odl_tb5_device *dev,
		       size_t offset, size_t len);

/* ── Stream management ───────────────────────────────────────────────── */

/* Returns a stream holding a reference for the caller; drop it with
 * odl_tb5_stream_put(). odl_tb5_stream_destroy() needs the caller to hold a
 * reference and may be called more than once; only the call that destroys
 * the stream returns true. */
struct odl_tb5_stream *odl_tb5_stream_create(struct odl_tb5_device *dev,
					     struct odl_tb5_file_ctx *owner,
					     u8 filter_id);
bool odl_tb5_stream_destroy(struct odl_tb5_stream *stream);
void odl_tb5_stream_bind(struct odl_tb5_stream *stream, u8 peer_id);
void odl_tb5_streams_destroy_all(struct odl_tb5_device *dev);
void odl_tb5_stream_put(struct odl_tb5_stream *stream);
struct odl_tb5_stream *odl_tb5_stream_lookup(struct odl_tb5_device *dev,
					     u8 stream_id);

/* ── Stream TX/RX operations ─────────────────────────────────────────── */

int  odl_tb5_stream_send(struct odl_tb5_stream *stream,
			 u8 dst_id, const void __user *data, size_t len);
int  odl_tb5_stream_recv(struct odl_tb5_stream *stream,
			 void __user *buf, size_t buf_len,
			 u8 *src_id, u32 *actual_len, u8 flags);
int  odl_tb5_stream_wait_tx(struct odl_tb5_stream *stream, u32 timeout_ms);
int  odl_tb5_stream_wait_rx(struct odl_tb5_stream *stream, u32 timeout_ms);

/* ── TX drain worker ─────────────────────────────────────────────────── */

void odl_tb5_tx_drain_work_fn(struct work_struct *work);

/* ── RX poll worker (start_poll callback mechanism) ──────────────────── */

enum hrtimer_restart odl_tb5_rx_poll_timer_fn(struct hrtimer *timer);
void odl_tb5_rx_start_poll(void *data);
void odl_tb5_rx_reap_work_fn(struct work_struct *work);

/* ── Ring callbacks ──────────────────────────────────────────────────── */

void odl_tb5_tx_callback(struct tb_ring *ring,
			 struct ring_frame *frame, bool canceled);
void odl_tb5_tx_batch_callback(struct tb_ring *ring,
			       struct ring_frame *frame, bool canceled);
void odl_tb5_rx_callback(struct tb_ring *ring,
			 struct ring_frame *frame, bool canceled);

struct odl_tb5_device *odl_tb5_rx_ring_to_dev(struct tb_ring *ring);

/* ── RX repost ───────────────────────────────────────────────────────── */

void odl_tb5_rx_repost(struct odl_tb5_device *dev);

/* ── Character device ────────────────────────────────────────────────── */

int  odl_tb5_chardev_init(void);
void odl_tb5_chardev_exit(void);
int  odl_tb5_chardev_create(struct odl_tb5_device *dev);
void odl_tb5_chardev_destroy(struct odl_tb5_device *dev);

/* ── Protocol handshake ──────────────────────────────────────────────── */

extern const uuid_t odl_tb5_proto_uuid;

int  odl_tb5_proto_register(void);
void odl_tb5_proto_unregister(void);

int  odl_tb5_proto_init(struct odl_tb5_device *dev);
void odl_tb5_proto_exit(struct odl_tb5_device *dev);
int  odl_tb5_proto_send_login(struct odl_tb5_device *dev);
int  odl_tb5_proto_send_logout(struct odl_tb5_device *dev);
void odl_tb5_proto_stop_paths(struct odl_tb5_device *dev);

#endif /* ODL_TB5_CORE_H */
