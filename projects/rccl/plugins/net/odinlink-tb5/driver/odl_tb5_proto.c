// SPDX-License-Identifier: MIT
/*
 * OdinLink Thunderbolt 5 - Login/Logout Handshake Protocol
 *
 * Implements the XDomain login/logout handshake between two OdinLink
 * peers.  The protocol follows the same pattern as thunderbolt-net
 * (drivers/net/thunderbolt.c):
 *
 *   1. Both sides advertise the "odinlink" protocol via their property
 *      directory so that XDomain discovery matches the service.
 *   2. Both sides schedule a login work item that sends a login request
 *      via tb_xdomain_request() and waits for a response.
 *   3. A global protocol handler receives incoming login requests from
 *      the peer and sends back a login response.
 *   4. When a side has both sent and received a successful login the
 *      XDomain paths are enabled, DMA rings are started, and the
 *      connection enters the CONNECTED state.
 *
 * Part of the odl_tb5.ko multi-file module alongside:
 *   odl_tb5_service.c   - Thunderbolt service probe / remove
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA buffer management
 *   odl_tb5_chardev.c   - Character device (ioctl / mmap interface)
 */

#include "odl_tb5_core.h"
#include <linux/delay.h>

#define ODL_TB5_MSG_LOGIN      1
#define ODL_TB5_MSG_LOGIN_RSP  2
#define ODL_TB5_MSG_LOGOUT     3

#define ODL_TB5_LOGIN_TIMEOUT  500
#define ODL_TB5_ENABLE_RETRIES 5
#define ODL_TB5_ENABLE_DELAY   200

struct odl_tb5_xd_header {
	u32	route_hi;
	u32	route_lo;
	u32	length_sn;
	uuid_t	uuid;
	u32	type;
};

struct odl_tb5_login_msg {
	struct odl_tb5_xd_header xd_hdr;
	u32 proto_version;
	u32 transmit_path;
	u32 reserved[2];
	uuid_t sender_uuid;
};

struct odl_tb5_login_response {
	struct odl_tb5_xd_header xd_hdr;
	u32 status;
	u32 transmit_path;
	u32 reserved[2];
};

struct odl_tb5_logout_msg {
	struct odl_tb5_xd_header xd_hdr;
	uuid_t sender_uuid;	/* absent in logouts from older drivers */
};

static void odl_tb5_login_work_fn(struct work_struct *work);
static void odl_tb5_connect_work_fn(struct work_struct *work);
static void odl_tb5_restart_work_fn(struct work_struct *work);
static int  odl_tb5_complete_connection(struct odl_tb5_device *dev);

#define XD_HDR_SIZE_DW  3
#define XD_SN_MASK      0x18000000u

static void odl_tb5_xd_header_init(struct odl_tb5_xd_header *hdr,
				    struct tb_xdomain *xd, u32 type,
				    size_t total_size)
{
	hdr->route_hi  = upper_32_bits(xd->route);
	hdr->route_lo  = lower_32_bits(xd->route);
	hdr->length_sn = total_size / 4 - XD_HDR_SIZE_DW;
	hdr->uuid      = odl_tb5_proto_uuid;
	hdr->type      = type;
}

/*
 * Every directly cabled peer sits at route 2 of its own domain, so with two
 * or more peers the route alone does not say which link a message is for.
 * Match the sender's UUID.  Only a message without one (a logout from an
 * older driver) falls back to the route, and only if a single device has it.
 * A login from a peer whose device is not probed yet matches nothing; the
 * peer retries it.
 */
static struct odl_tb5_device *
odl_tb5_find_device_by_route(u64 route, const uuid_t *sender_uuid)
{
	struct odl_tb5_device *dev;
	struct odl_tb5_device *route_match = NULL;
	int route_matches = 0;

	list_for_each_entry(dev, &odl_tb5_devices_list, list) {
		if (dev->xd->route != route)
			continue;

		if (sender_uuid) {
			if (dev->xd->remote_uuid &&
			    uuid_equal(dev->xd->remote_uuid, sender_uuid))
				return dev;
			continue;
		}
		route_match = dev;
		route_matches++;
	}
	return route_matches == 1 ? route_match : NULL;
}

static int odl_tb5_proto_handle_packet(const void *buf, size_t size,
				       void *data)
{
	const struct odl_tb5_xd_header *hdr = buf;
	struct odl_tb5_device *dev;
	u64 route;
	bool need_complete = false;

	if (size < sizeof(*hdr))
		return 0;

	route = (((u64)hdr->route_hi << 32) | hdr->route_lo) & ~BIT_ULL(63);

	mutex_lock(&odl_tb5_devices_lock);

	switch (hdr->type) {
	case ODL_TB5_MSG_LOGIN: {
		const struct odl_tb5_login_msg *pkg = buf;
		struct odl_tb5_login_response resp = { };
		int ret;

		if (size < sizeof(*pkg)) {
			mutex_unlock(&odl_tb5_devices_lock);
			return 0;
		}

		dev = odl_tb5_find_device_by_route(route, &pkg->sender_uuid);
		if (!dev) {
			mutex_unlock(&odl_tb5_devices_lock);
			pr_warn("OdinLink: login route %llx from %pUb — no matching device\n",
				route, &pkg->sender_uuid);
			return 0;
		}

		pr_info("OdinLink: received login from peer "
			"(version=%u, tx_path=%u, sender=%pUb)\n",
			pkg->proto_version, pkg->transmit_path,
			&pkg->sender_uuid);

		resp.xd_hdr.route_hi  = upper_32_bits(dev->xd->route);
		resp.xd_hdr.route_lo  = lower_32_bits(dev->xd->route);
		resp.xd_hdr.length_sn =
			(hdr->length_sn & XD_SN_MASK) |
			(sizeof(resp) / 4 - XD_HDR_SIZE_DW);
		resp.xd_hdr.uuid      = odl_tb5_proto_uuid;
		resp.xd_hdr.type      = ODL_TB5_MSG_LOGIN_RSP;
		resp.status            = 0;
		resp.transmit_path     = dev->local_tx_hopid;

		ret = tb_xdomain_response(dev->xd, &resp, sizeof(resp),
					  TB_CFG_PKG_XDOMAIN_RESP);
		pr_info("OdinLink: sent login response (ret=%d, route=%llx, "
			"sn=%u, tx_hopid=%d)\n",
			ret, dev->xd->route,
			(hdr->length_sn & XD_SN_MASK) >> 27,
			dev->local_tx_hopid);

		mutex_lock(&dev->state_lock);
		if (dev->state != ODL_TB5_STATE_HANDSHAKE) {
			/*
			 * While both peers are verifying, duplicate login
			 * requests are harmless.  A READY peer, however, no
			 * longer has verify RX posted.  Receiving a login there
			 * means the other side restarted and needs us to restart
			 * as well, even when its hop ID did not change.
			 */
			if (dev->state == ODL_TB5_STATE_CONNECTED &&
			    dev->remote_tx_hopid == pkg->transmit_path) {
				pr_info("OdinLink: duplicate login from peer "
					"(state=%d), keeping current paths\n",
					dev->state);
				mutex_unlock(&dev->state_lock);
				mutex_unlock(&odl_tb5_devices_lock);
				return 1;
			}
			pr_info("OdinLink: peer restarted (our state=%d), "
				"scheduling restart\n", dev->state);
			dev->stale_remote_tx_hopid = dev->remote_tx_hopid;
			dev->remote_tx_hopid = pkg->transmit_path;
			dev->login_received = true;
			mutex_unlock(&dev->state_lock);
			/* Under the list lock: see odl_tb5_remove() */
			if (!atomic_read(&dev->removing))
				schedule_work(&dev->restart_work);
			mutex_unlock(&odl_tb5_devices_lock);
			return 1;
		}

		dev->remote_tx_hopid = pkg->transmit_path;
		dev->login_received = true;
		if (dev->login_sent)
			need_complete = true;
		mutex_unlock(&dev->state_lock);

		if (need_complete && !atomic_read(&dev->removing))
			schedule_work(&dev->connect_work);
		mutex_unlock(&odl_tb5_devices_lock);

		return 1;
	}

	case ODL_TB5_MSG_LOGOUT: {
		const struct odl_tb5_logout_msg *pkg = buf;

		dev = odl_tb5_find_device_by_route(route,
				size >= sizeof(*pkg) ? &pkg->sender_uuid : NULL);
		if (!dev) {
			mutex_unlock(&odl_tb5_devices_lock);
			pr_warn("OdinLink: logout route %llx — no matching device\n",
				route);
			return 0;
		}

		pr_info("OdinLink: received logout from peer %pUb\n",
			dev->xd->remote_uuid);

		mutex_lock(&dev->state_lock);
		dev->stale_remote_tx_hopid = dev->remote_tx_hopid;
		dev->login_received = false;
		dev->login_sent = false;
		mutex_unlock(&dev->state_lock);

		if (!atomic_read(&dev->removing))
			schedule_work(&dev->restart_work);
		mutex_unlock(&odl_tb5_devices_lock);

		return 1;
	}

	default:
		mutex_unlock(&odl_tb5_devices_lock);
		return 0;
	}
}

static struct tb_protocol_handler odl_tb5_handler = {
	.uuid     = &odl_tb5_proto_uuid,
	.callback = odl_tb5_proto_handle_packet,
};

int odl_tb5_proto_register(void)
{
	return tb_register_protocol_handler(&odl_tb5_handler);
}

void odl_tb5_proto_unregister(void)
{
	tb_unregister_protocol_handler(&odl_tb5_handler);
}

/* Send a login request to the peer and process the response. */
int odl_tb5_proto_send_login(struct odl_tb5_device *dev)
{
	struct odl_tb5_login_msg msg = { };
	struct odl_tb5_login_response resp = { };
	bool need_complete = false;
	int ret;

	odl_tb5_xd_header_init(&msg.xd_hdr, dev->xd, ODL_TB5_MSG_LOGIN,
			       sizeof(msg));
	msg.proto_version = ODL_TB5_PROTOCOL_VER;
	msg.transmit_path = dev->local_tx_hopid;
	if (dev->xd && dev->xd->local_uuid)
		memcpy(&msg.sender_uuid, dev->xd->local_uuid,
		       sizeof(msg.sender_uuid));

	ret = tb_xdomain_request(dev->xd, &msg, sizeof(msg),
				 TB_CFG_PKG_XDOMAIN_REQ,
				 &resp, sizeof(resp),
				 TB_CFG_PKG_XDOMAIN_RESP,
				 ODL_TB5_LOGIN_TIMEOUT);
	if (ret) {
		pr_warn("OdinLink: login request failed: %d\n", ret);
		return ret;
	}

	if (!uuid_equal(&resp.xd_hdr.uuid, &odl_tb5_proto_uuid)) {
		pr_warn("OdinLink: login response UUID mismatch\n");
		return -EPROTO;
	}

	if (resp.xd_hdr.type != ODL_TB5_MSG_LOGIN_RSP) {
		pr_warn("OdinLink: unexpected response type %u\n",
			resp.xd_hdr.type);
		return -EPROTO;
	}

	if (resp.status != 0) {
		pr_warn("OdinLink: peer rejected login with status %u\n",
			resp.status);
		return -ECONNREFUSED;
	}

	mutex_lock(&dev->state_lock);
	dev->remote_tx_hopid = resp.transmit_path;
	dev->login_sent = true;
	if (dev->login_received && dev->state == ODL_TB5_STATE_HANDSHAKE)
		need_complete = true;
	mutex_unlock(&dev->state_lock);

	pr_info("OdinLink: login sent OK, remote_tx_hopid=%d\n",
		dev->remote_tx_hopid);

	if (need_complete && !atomic_read(&dev->removing))
		schedule_work(&dev->connect_work);

	return 0;
}

/* Finish handshake and bring link up. */
static int odl_tb5_complete_connection(struct odl_tb5_device *dev)
{
	int ret, i;

	ret = tb_xdomain_alloc_in_hopid(dev->xd, dev->remote_tx_hopid);
	if (ret < 0) {
		pr_err("OdinLink: failed to allocate input HopID: %d\n", ret);
		return ret;
	}
	ret = odl_tb5_rings_start(dev);
	if (ret) {
		pr_err("OdinLink: failed to start rings: %d\n", ret);
		tb_xdomain_release_in_hopid(dev->xd, dev->remote_tx_hopid);
		return ret;
	}

	dev->peer_verify_done = false;

	{
		size_t rx_prime = (size_t)ODL_TB5_FRAME_SIZE * 16;

		ret = odl_tb5_submit_rx(dev, 0, rx_prime);
		if (ret) {
			pr_err("OdinLink: failed to prime RX: %d\n", ret);
			odl_tb5_rings_stop(dev);
			tb_xdomain_release_in_hopid(dev->xd,
						    dev->remote_tx_hopid);
			return ret;
		}
		pr_info("OdinLink: RX primed with 16 frames before "
			"enable_paths\n");
	}

	for (i = 0; i < ODL_TB5_ENABLE_RETRIES; i++) {
		ret = tb_xdomain_enable_paths(dev->xd,
					      dev->local_tx_hopid,
					      dev->tx.ring->hop,
					      dev->remote_tx_hopid,
					      dev->rx.ring->hop);
		if (!ret)
			break;

		if (i < ODL_TB5_ENABLE_RETRIES - 1) {
			pr_warn("OdinLink: enable_paths failed (%d), "
				"retry %d/%d in %d ms\n",
				ret, i + 1, ODL_TB5_ENABLE_RETRIES,
				ODL_TB5_ENABLE_DELAY);
			msleep(ODL_TB5_ENABLE_DELAY);
		}
	}

	if (ret) {
		pr_err("OdinLink: failed to enable XDomain paths "
		       "after %d attempts: %d\n",
		       ODL_TB5_ENABLE_RETRIES, ret);
		odl_tb5_rings_stop(dev);
		tb_xdomain_release_in_hopid(dev->xd, dev->remote_tx_hopid);
		return ret;
	}

	mutex_lock(&dev->state_lock);
	dev->state = ODL_TB5_STATE_CONNECTED;
	mutex_unlock(&dev->state_lock);

	pr_info("OdinLink: connected to peer "
		"(local_tx_hopid=%d, remote_tx_hopid=%d, "
		"tx_ring_hop=%d, rx_ring_hop=%d, "
		"ring_size=%d, E2E enabled)\n",
		dev->local_tx_hopid, dev->remote_tx_hopid,
		dev->tx.ring->hop, dev->rx.ring->hop,
		dev->tx.ring_size);

	/* Allocate frame pool early so verify uses the non-blocking
	 * pool path for PING/PONG instead of the legacy submit_tx
	 * which blocks waiting for TX completion (unreliable on
	 * Barlow Ridge). */
	if (!dev->frame_pool.slots) {
		int pool_ret = odl_tb5_frame_pool_alloc(dev);

		if (pool_ret)
			pr_warn("OdinLink: frame pool alloc failed (%d), "
				"verify will use legacy path\n", pool_ret);
	}

	/* RX callback assembly must use memory reserved in process context.
	 * Failing closed here prevents an IRQ-time allocation failure from
	 * silently dropping a later collective message. */
	if (!dev->rx_pool.storage) {
		int pool_ret = odl_tb5_rx_pool_alloc(dev);

		if (pool_ret) {
			pr_err("OdinLink: RX assembly pool allocation failed: %d\n",
			       pool_ret);
			return pool_ret;
		}
	}

	/* Allocate batch buffer pool for throughput-mode TX. */
	if (!dev->batch_pool.bufs[0].virt) {
		int bret = odl_tb5_batch_pool_alloc(dev);

		if (bret)
			pr_warn("OdinLink: batch pool alloc failed (%d), "
				"throughput mode disabled\n", bret);
	}

	if (atomic_read(&dev->removing))
		return -ENODEV;

	hrtimer_start(&dev->rx_poll_timer,
		      ns_to_ktime(ODL_TB5_POLL_INTERVAL_NS),
		      HRTIMER_MODE_REL);
	schedule_work(&dev->verify_work);

	return 0;
}

/* Deferred connection completion in safe work context. */
static void odl_tb5_connect_work_fn(struct work_struct *work)
{
	struct odl_tb5_device *dev =
		container_of(work, struct odl_tb5_device, connect_work);
	int ret;

	ret = odl_tb5_complete_connection(dev);
	if (ret) {
		mutex_lock(&dev->state_lock);
		dev->login_sent = false;
		dev->login_received = false;
		mutex_unlock(&dev->state_lock);

		if (atomic_read(&dev->removing))
			return;
		pr_warn("OdinLink: connection completion failed (%d), "
			"retrying handshake\n", ret);
		schedule_delayed_work(&dev->login_work,
				      msecs_to_jiffies(1000));
	}
}

/* Write a kernel DMA control message (ping or pong) via frame pool. */
static int odl_tb5_send_dma_msg(struct odl_tb5_device *dev, u32 type)
{
	struct odl_tb5_frame_slot *slot;
	struct odl_tb5_dma_hdr *dhdr;
	int ret;

	/* Use frame pool for non-blocking send (each msg gets its own
	 * slot, no drain wait).  Write raw DMA header at offset 0
	 * (no stream header) — the RX side uses legacy frames during
	 * verify and expects DMA magic at offset 0. */
	if (dev->frame_pool.slots) {
		slot = odl_tb5_frame_pool_get(&dev->frame_pool);
		if (!slot)
			return -ENOMEM;

		dhdr = slot->virt;
		memset(dhdr, 0, sizeof(*dhdr));
		dhdr->magic = cpu_to_le32(ODL_TB5_DMA_MAGIC);
		dhdr->type  = cpu_to_le32(type);

		slot->frame.size = sizeof(*dhdr);
		slot->frame.sof = ODL_TB5_PDF_SOF_CTRL;
		slot->frame.eof = ODL_TB5_PDF_EOF_CTRL;
		slot->frame.callback = odl_tb5_tx_callback;
		slot->tx_msg = NULL;

		ret = tb_ring_tx(dev->tx.ring, &slot->frame);
		if (ret < 0) {
			odl_tb5_frame_pool_put(&dev->frame_pool, slot);
			return ret;
		}

		return 0;
	}

	/* Legacy fallback (before frame pool is allocated) */
	{
		struct odl_tb5_dma_hdr *hdr;

		hdr = dev->tx.bufs[dev->tx.front].virt;
		memset(hdr, 0, sizeof(*hdr));
		hdr->magic = cpu_to_le32(ODL_TB5_DMA_MAGIC);
		hdr->type  = cpu_to_le32(type);

		return odl_tb5_submit_tx(dev, 0, sizeof(*hdr), true);
	}
}

/* Respond to incoming DMA PING messages with a PONG. */
static void odl_tb5_ctrl_reply_work_fn(struct work_struct *work)
{
	struct odl_tb5_device *dev =
		container_of(work, struct odl_tb5_device, ctrl_reply_work);
	int type = dev->verify_rx_type;

	if (type == ODL_TB5_DMA_PING) {
		pr_info("OdinLink: DMA ping received, sending pong\n");
		odl_tb5_send_dma_msg(dev, ODL_TB5_DMA_PONG);
	} else {
		pr_warn("OdinLink: unexpected DMA ctrl message type %d\n",
			type);
	}
}


/* Post-connection DMA verification via ping/pong exchange.
 *
 * IMPORTANT: We must NOT stop/start the RX ring between attempts.
 * Each ring stop cancels all pending RX frames, creating a dead
 * window where incoming PONGs are lost.  Instead, post enough RX
 * frames up front and just keep sending PINGs until a PONG arrives.
 *
 * After local ping/pong succeeds, keep RX posted and exchange a
 * VERIFY_DONE marker. This prevents one side from resetting its rings
 * while the peer is still sending verify PINGs.
 */
static void odl_tb5_verify_work_fn(struct work_struct *work)
{
	struct odl_tb5_device *dev =
		container_of(work, struct odl_tb5_device, verify_work);
	long ret;
	int attempt;

	if (atomic_read(&dev->removing))
		return;

	dev->pong_received = false;

	/* Use frame pool for RX during verify — each pool slot is
	 * independent and auto-reposts after consumption, so we never
	 * run out of RX frames.  The legacy submit_rx only posts 16
	 * frames and can't repost without a ring reset. */
	if (dev->frame_pool.slots) {
		dev->rx_target = dev->frame_pool.size / 2;
		odl_tb5_rx_repost(dev);
		pr_info("OdinLink: verify using pool RX (target=%d)\n",
			dev->rx_target);
	} else {
		size_t buf_size = (size_t)ODL_TB5_FRAME_SIZE * 16;

		ret = odl_tb5_submit_rx(dev, 0, buf_size);
		if (ret) {
			pr_warn("OdinLink: DMA verify: failed to post RX "
				"(%ld)\n", ret);
			goto out_reset;
		}
	}

	for (attempt = 0; attempt < 300; attempt++) {
		if (atomic_read(&dev->removing) ||
		    dev->state != ODL_TB5_STATE_CONNECTED)
			goto out_reset;

		flush_work(&dev->ctrl_reply_work);

		ret = odl_tb5_send_dma_msg(dev, ODL_TB5_DMA_PING);
		if (ret) {
			pr_warn("OdinLink: DMA verify: send ping failed "
				"(%ld)\n", ret);
			goto out_reset;
		}

		if (attempt == 0)
			pr_info("OdinLink: DMA ping sent, "
				"waiting for pong\n");

		ret = wait_event_interruptible_timeout(
				dev->verify_waitq,
				dev->pong_received,
				msecs_to_jiffies(100));
		if (ret > 0)
			break;

		if (ret < 0)
			goto out_reset;

		if ((attempt + 1) % 50 == 0)
			pr_info("OdinLink: DMA ping attempt %d, "
				"still waiting for pong\n", attempt + 1);

		/* Do NOT reset the RX ring here — that kills in-flight
		 * frames and creates dead windows where PONGs are lost. */
	}

	if (!dev->pong_received) {
		pr_err("OdinLink: DMA verify failed after %d attempts\n",
		       attempt);
		goto out_reset;
	}

	ret = odl_tb5_send_dma_msg(dev, ODL_TB5_DMA_VERIFY_DONE);
	if (ret) {
		pr_warn("OdinLink: DMA verify: send done failed (%ld)\n",
			ret);
		goto out_reset;
	}
	pr_info("OdinLink: local DMA verify done, waiting for peer\n");

	for (attempt = 0; attempt < 300 && !dev->peer_verify_done; attempt++) {
		if (atomic_read(&dev->removing) ||
		    dev->state != ODL_TB5_STATE_CONNECTED)
			goto out_reset;

		ret = wait_event_interruptible_timeout(
				dev->verify_waitq,
				dev->peer_verify_done,
				msecs_to_jiffies(100));
		if (ret > 0)
			break;

		if (ret < 0)
			goto out_reset;

		flush_work(&dev->ctrl_reply_work);

		ret = odl_tb5_send_dma_msg(dev, ODL_TB5_DMA_VERIFY_DONE);
		if (ret) {
			pr_warn("OdinLink: DMA verify: resend done failed "
				"(%ld)\n", ret);
			goto out_reset;
		}

		if ((attempt + 1) % 50 == 0)
			pr_info("OdinLink: peer verify-done wait attempt %d\n",
				attempt + 1);
	}

	if (!dev->peer_verify_done) {
		pr_err("OdinLink: peer verify-done not received after %d attempts\n",
		       attempt);
		goto out_reset;
	}

	pr_info("OdinLink: DMA path verified on both peers, resetting rings for userspace\n");

	flush_work(&dev->ctrl_reply_work);
	hrtimer_cancel(&dev->rx_poll_timer);
	odl_tb5_rings_reset(dev);

	mutex_lock(&dev->state_lock);
	dev->state = ODL_TB5_STATE_READY;
	mutex_unlock(&dev->state_lock);

	/*
	 * Don't post pool frames yet — legacy consumers (daemon, CLI)
	 * don't use stream headers.  Pool RX repost starts when the
	 * first stream is opened via STREAM_OPEN ioctl.
	 */
	dev->rx_target = 0;
	atomic_set(&dev->rx_posted, 0);

	/* Restart the hrtimer poll for stream data — NHI MSI-X
	 * interrupts fire but descriptor write-back can lag, so we poll
	 * at 50 us to keep latency low. */
	hrtimer_start(&dev->rx_poll_timer,
		      ns_to_ktime(ODL_TB5_POLL_INTERVAL_NS),
		      HRTIMER_MODE_REL);

	pr_info("OdinLink: entering READY state\n");
	return;

out_reset:
	if (atomic_read(&dev->removing))
		return;
	hrtimer_cancel(&dev->rx_poll_timer);
	odl_tb5_rings_reset(dev);
	mutex_lock(&dev->state_lock);
	if (dev->stale_remote_tx_hopid < 0)
		dev->stale_remote_tx_hopid = dev->remote_tx_hopid;
	mutex_unlock(&dev->state_lock);
	pr_warn("OdinLink: DMA verify failed, restarting handshake\n");
	schedule_work(&dev->restart_work);
}

/* Tear down stale connection and restart the handshake. */
/*
 * Tear down the XDomain paths and stop the rings, if a connection brought
 * them up. Shared by restart and remove, so whichever runs first does it once.
 */
void odl_tb5_proto_stop_paths(struct odl_tb5_device *dev)
{
	int remote_hopid = dev->stale_remote_tx_hopid >= 0 ?
		dev->stale_remote_tx_hopid : dev->remote_tx_hopid;

	if (dev->tx.started) {
		if (remote_hopid >= 0)
			tb_xdomain_disable_paths(dev->xd,
						 dev->local_tx_hopid,
						 dev->tx.ring->hop,
						 remote_hopid,
						 dev->rx.ring->hop);
		odl_tb5_rings_stop(dev);
		if (remote_hopid >= 0)
			tb_xdomain_release_in_hopid(dev->xd, remote_hopid);
	}
}

static void odl_tb5_restart_work_fn(struct work_struct *work)
{
	struct odl_tb5_device *dev =
		container_of(work, struct odl_tb5_device, restart_work);

	hrtimer_cancel(&dev->rx_poll_timer);
	cancel_work_sync(&dev->verify_work);
	cancel_work_sync(&dev->ctrl_reply_work);
	cancel_work_sync(&dev->connect_work);
	cancel_delayed_work_sync(&dev->login_work);
	dev->pong_received = false;
	dev->peer_verify_done = false;

	odl_tb5_proto_stop_paths(dev);

	mutex_lock(&dev->state_lock);
	dev->state = ODL_TB5_STATE_HANDSHAKE;
	dev->login_sent = false;
	dev->login_retries = 0;
	dev->stale_remote_tx_hopid = -1;
	mutex_unlock(&dev->state_lock);

	if (atomic_read(&dev->removing))
		return;
	pr_info("OdinLink: connection restarted, beginning handshake\n");
	schedule_delayed_work(&dev->login_work, 0);
}

/* Delayed work handler that retries login with exponential backoff. */
static void odl_tb5_login_work_fn(struct work_struct *work)
{
	struct odl_tb5_device *dev =
		container_of(work, struct odl_tb5_device, login_work.work);
	unsigned long delay_ms;
	int ret;

	ret = odl_tb5_proto_send_login(dev);
	if (ret) {
		dev->login_retries++;

		delay_ms = ODL_TB5_LOGIN_TIMEOUT <<
			   min_t(int, dev->login_retries, 4);
		if (delay_ms > 5000)
			delay_ms = 5000;

		if (dev->login_retries <= 5 ||
		    dev->login_retries % 10 == 0)
			pr_info("OdinLink: login attempt %d failed (%d), "
				"retrying in %lu ms\n",
				dev->login_retries, ret, delay_ms);

		schedule_delayed_work(&dev->login_work,
				      msecs_to_jiffies(delay_ms));
	}
}

/* Send a logout notification to the peer. */
int odl_tb5_proto_send_logout(struct odl_tb5_device *dev)
{
	struct odl_tb5_logout_msg msg = { };
	struct odl_tb5_xd_header resp = { };

	odl_tb5_xd_header_init(&msg.xd_hdr, dev->xd, ODL_TB5_MSG_LOGOUT,
			       sizeof(msg));
	if (dev->xd->local_uuid)
		memcpy(&msg.sender_uuid, dev->xd->local_uuid,
		       sizeof(msg.sender_uuid));

	tb_xdomain_request(dev->xd, &msg, sizeof(msg),
			   TB_CFG_PKG_XDOMAIN_REQ,
			   &resp, sizeof(resp),
			   TB_CFG_PKG_XDOMAIN_RESP,
			   ODL_TB5_LOGIN_TIMEOUT);

	mutex_lock(&dev->state_lock);
	dev->state = ODL_TB5_STATE_DISCONNECTED;
	mutex_unlock(&dev->state_lock);

	pr_info("OdinLink: logout sent to peer\n");

	return 0;
}

/* Initialise the protocol layer for a device. */
int odl_tb5_proto_init(struct odl_tb5_device *dev)
{
	INIT_DELAYED_WORK(&dev->login_work, odl_tb5_login_work_fn);
	INIT_WORK(&dev->connect_work, odl_tb5_connect_work_fn);
	INIT_WORK(&dev->restart_work, odl_tb5_restart_work_fn);
	INIT_WORK(&dev->verify_work, odl_tb5_verify_work_fn);
	INIT_WORK(&dev->ctrl_reply_work, odl_tb5_ctrl_reply_work_fn);
	hrtimer_setup(&dev->rx_poll_timer, odl_tb5_rx_poll_timer_fn,
		      CLOCK_MONOTONIC, HRTIMER_MODE_REL);
	init_waitqueue_head(&dev->verify_waitq);

	dev->login_retries  = 0;
	dev->login_sent     = false;
	dev->login_received = false;
	dev->pong_received  = false;
	dev->peer_verify_done = false;

	mutex_lock(&dev->state_lock);
	dev->state = ODL_TB5_STATE_HANDSHAKE;
	mutex_unlock(&dev->state_lock);

	schedule_delayed_work(&dev->login_work, 0);

	return 0;
}

/* Tear down the protocol layer for a device. */
void odl_tb5_proto_exit(struct odl_tb5_device *dev)
{
	hrtimer_cancel(&dev->rx_poll_timer);
	cancel_work_sync(&dev->verify_work);
	cancel_work_sync(&dev->ctrl_reply_work);
	cancel_work_sync(&dev->restart_work);
	cancel_work_sync(&dev->connect_work);
	cancel_delayed_work_sync(&dev->login_work);
}
