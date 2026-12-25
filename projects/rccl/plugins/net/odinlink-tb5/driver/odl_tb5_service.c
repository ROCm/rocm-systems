// SPDX-License-Identifier: MIT
/*
 * OdinLink Thunderbolt 5 - Service Driver Registration
 *
 * Thunderbolt service probe/remove, module init/exit, and global device list.
 * Part of the odl_tb5.ko multi-file module alongside:
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA buffer management
 *   odl_tb5_chardev.c   - Character device (ioctl / mmap interface)
 *   odl_tb5_proto.c     - OdinLink login/logout handshake protocol
 */

#include "odl_tb5_core.h"

LIST_HEAD(odl_tb5_devices_list);
DEFINE_MUTEX(odl_tb5_devices_lock);

static DEFINE_IDA(odl_tb5_ida);

unsigned int odl_ring_size = ODL_TB5_RING_SIZE_DEFAULT;
module_param(odl_ring_size, uint, 0444);
MODULE_PARM_DESC(odl_ring_size,
	"NHI ring entries per direction (power-of-2, default 4096 = 16 MB/batch)");

unsigned int odl_rx_pool_mb = ODL_TB5_RX_POOL_MB_DEFAULT;
module_param(odl_rx_pool_mb, uint, 0444);
MODULE_PARM_DESC(odl_rx_pool_mb,
	"Preallocated RX assembly memory per device in MB (default 64)");

/* Read-only feature flag: STREAM_RECV honours ODL_TB5_XFER_F_NOWAIT. User
 * space checks /sys/module/odl_tb5/parameters/rx_nowait before busy-polling,
 * since an older driver ignores the flag and blocks. */
static int rx_nowait = 1;
module_param(rx_nowait, int, 0444);
MODULE_PARM_DESC(rx_nowait, "STREAM_RECV supports ODL_TB5_XFER_F_NOWAIT (read-only)");

const uuid_t odl_tb5_proto_uuid =
	UUID_INIT(0x4f444c4e, 0x4b54, 0x4235,
		  0x4f, 0x44, 0x49, 0x4e, 0x4c, 0x49, 0x4e, 0x4b);

static struct tb_property_dir *odl_tb5_property_dir;

static const struct tb_service_id odl_tb5_ids[] = {
	{ TB_SERVICE(ODL_TB5_PROTOCOL_KEY, ODL_TB5_PROTOCOL_ID) },
	{ }
};
MODULE_DEVICE_TABLE(tbsvc, odl_tb5_ids);

static int odl_tb5_probe(struct tb_service *svc,
			 const struct tb_service_id *id)
{
	struct odl_tb5_device *dev;
	int ret;

	dev = kzalloc(sizeof(*dev), GFP_KERNEL);
	if (!dev)
		return -ENOMEM;

	dev->svc = svc;
	/* Open files can outlive the service; keep the xdomain until then */
	dev->xd  = tb_xdomain_get(tb_service_parent(svc));
	kref_init(&dev->kref);

	ret = ida_alloc_max(&odl_tb5_ida, ODL_TB5_MAX_DEVICES - 1, GFP_KERNEL);
	if (ret < 0) {
		tb_xdomain_put(dev->xd);
		kfree(dev);
		return ret;
	}
	dev->index = ret;
	dev->local_tx_hopid = -1;
	dev->remote_tx_hopid = -1;
	dev->stale_remote_tx_hopid = -1;

	dev->state = ODL_TB5_STATE_DISCONNECTED;

	mutex_init(&dev->state_lock);
	spin_lock_init(&dev->tx.lock);
	spin_lock_init(&dev->rx.lock);
	init_waitqueue_head(&dev->tx.waitq);
	init_waitqueue_head(&dev->rx.waitq);
	atomic_set(&dev->tx.completed, 0);
	atomic_set(&dev->tx.submitted, 0);
	atomic_set(&dev->rx.completed, 0);
	atomic_set(&dev->rx.submitted, 0);
	atomic_set(&dev->open_count, 0);

	/* Stream management init */
	hash_init(dev->streams);
	ida_init(&dev->stream_ida);
	mutex_init(&dev->stream_lock);
	INIT_WORK(&dev->tx_drain_work, odl_tb5_tx_drain_work_fn);
	INIT_WORK(&dev->rx_reap_work, odl_tb5_rx_reap_work_fn);
	mutex_init(&dev->rx_reap_lock);
	atomic_set(&dev->rx_posted, 0);
	dev->rx_target = 0;

	atomic_set(&dev->removing, 0);

	/* Adaptive TX mode defaults */
	dev->tx_adaptive.mode = ODL_TB5_TX_LATENCY;
	dev->tx_adaptive.consecutive_low = 0;
	dev->tx_adaptive.high_watermark = odl_ring_size * 3 / 4;
	dev->tx_adaptive.low_watermark  = odl_ring_size / 4;

	ret = odl_tb5_chardev_create(dev);
	if (ret) {
		pr_err("odl_tb5: chardev create failed for index %d: %d\n",
		       dev->index, ret);
		goto err_free_dev;
	}

	ret = odl_tb5_rings_alloc(dev);
	if (ret) {
		pr_err("odl_tb5: ring alloc failed for index %d: %d\n",
		       dev->index, ret);
		goto err_chardev;
	}

	ret = odl_tb5_dma_bufs_alloc(dev);
	if (ret) {
		pr_err("odl_tb5: DMA buf alloc failed for index %d: %d\n",
		       dev->index, ret);
		goto err_rings;
	}

	ret = odl_tb5_proto_init(dev);
	if (ret) {
		pr_err("odl_tb5: proto init failed for index %d: %d\n",
		       dev->index, ret);
		goto err_dma;
	}

	mutex_lock(&odl_tb5_devices_lock);
	list_add_tail_rcu(&dev->list, &odl_tb5_devices_list);
	mutex_unlock(&odl_tb5_devices_lock);

	tb_service_set_drvdata(svc, dev);

	pr_info("odl_tb5: probed device index %d on xdomain %pUb\n",
		dev->index, dev->xd->remote_uuid);

	return 0;

err_dma:
	odl_tb5_dma_bufs_free(dev);
err_rings:
	odl_tb5_rings_free(dev);
err_chardev:
	odl_tb5_chardev_destroy(dev);
err_free_dev:
	ida_free(&odl_tb5_ida, dev->index);
	tb_xdomain_put(dev->xd);
	kfree(dev);
	return ret;
}

static void odl_tb5_dev_release(struct kref *kref)
{
	struct odl_tb5_device *dev =
		container_of(kref, struct odl_tb5_device, kref);

	ida_destroy(&dev->stream_ida);

	odl_tb5_rx_pool_free(dev);
	odl_tb5_frame_pool_free(dev);
	odl_tb5_batch_pool_free(dev);
	odl_tb5_dma_bufs_free(dev);
	odl_tb5_rings_free(dev);

	tb_xdomain_put(dev->xd);
	kfree(dev);
}

void odl_tb5_dev_put(struct odl_tb5_device *dev)
{
	kref_put(&dev->kref, odl_tb5_dev_release);
}

static void odl_tb5_cancel_work(struct odl_tb5_device *dev)
{
	hrtimer_cancel(&dev->rx_poll_timer);

	cancel_work_sync(&dev->verify_work);
	cancel_work_sync(&dev->ctrl_reply_work);
	cancel_work_sync(&dev->restart_work);
	cancel_work_sync(&dev->connect_work);
	cancel_delayed_work_sync(&dev->login_work);
	cancel_work_sync(&dev->tx_drain_work);
	cancel_work_sync(&dev->rx_reap_work);
}

static void odl_tb5_remove(struct tb_service *svc)
{
	struct odl_tb5_device *dev = tb_service_get_drvdata(svc);
	enum odl_tb5_conn_state saved_state;

	if (!dev)
		return;

	/* Set under the list lock: the protocol handler finds the device and
	 * queues its work under that lock, and queues none once this is set. */
	mutex_lock(&odl_tb5_devices_lock);
	atomic_set(&dev->removing, 1);
	mutex_unlock(&odl_tb5_devices_lock);

	mutex_lock(&dev->state_lock);
	saved_state = dev->state;
	dev->state = ODL_TB5_STATE_DISCONNECTED;
	mutex_unlock(&dev->state_lock);

	if (saved_state == ODL_TB5_STATE_CONNECTED ||
	    saved_state == ODL_TB5_STATE_READY)
		odl_tb5_proto_send_logout(dev);

	/* Work that starts after removing is set queues no more work, but an
	 * item already running may queue one more; the second pass cancels it. */
	odl_tb5_cancel_work(dev);
	odl_tb5_cancel_work(dev);

	/* After the cancels: a restart that ran meanwhile has already torn
	 * the paths down, and doing it again frees the input HopID twice. */
	odl_tb5_proto_stop_paths(dev);
	odl_tb5_rings_stop(dev);

	mutex_lock(&odl_tb5_devices_lock);
	list_del_rcu(&dev->list);
	mutex_unlock(&odl_tb5_devices_lock);
	synchronize_rcu();

	odl_tb5_streams_destroy_all(dev);
	odl_tb5_chardev_destroy(dev);

	pr_info("odl_tb5: removed device index %d\n", dev->index);

	ida_free(&odl_tb5_ida, dev->index);
	/* Open files keep the rest until their release */
	odl_tb5_dev_put(dev);
}

static struct tb_service_driver odl_tb5_driver = {
	.driver.name	= "odl_tb5",
	.probe		= odl_tb5_probe,
	.remove		= odl_tb5_remove,
	.id_table	= odl_tb5_ids,
};

static int __init odl_tb5_init(void)
{
	int ret;

	if (odl_ring_size < ODL_TB5_RING_SIZE_MIN ||
	    odl_ring_size > ODL_TB5_RING_SIZE_MAX ||
	    !is_power_of_2(odl_ring_size)) {
		pr_warn("odl_tb5: invalid ring_size=%u, using default %u\n",
			odl_ring_size, ODL_TB5_RING_SIZE_DEFAULT);
		odl_ring_size = ODL_TB5_RING_SIZE_DEFAULT;
	}

	if (odl_rx_pool_mb < ODL_TB5_RX_POOL_MB_MIN ||
	    odl_rx_pool_mb > ODL_TB5_RX_POOL_MB_MAX) {
		pr_warn("odl_tb5: invalid rx_pool_mb=%u, using default %u\n",
			odl_rx_pool_mb, ODL_TB5_RX_POOL_MB_DEFAULT);
		odl_rx_pool_mb = ODL_TB5_RX_POOL_MB_DEFAULT;
	}

	ret = odl_tb5_chardev_init();
	if (ret) {
		pr_err("odl_tb5: chardev init failed: %d\n", ret);
		return ret;
	}

	odl_tb5_property_dir = tb_property_create_dir(&odl_tb5_proto_uuid);
	if (!odl_tb5_property_dir) {
		pr_err("odl_tb5: failed to create property directory\n");
		ret = -ENOMEM;
		goto err_chardev_exit;
	}

	ret = tb_property_add_immediate(odl_tb5_property_dir, "prtcid",
					ODL_TB5_PROTOCOL_ID);
	if (ret)
		goto err_property_dir;

	ret = tb_property_add_immediate(odl_tb5_property_dir, "prtcvers",
					ODL_TB5_PROTOCOL_VER);
	if (ret)
		goto err_property_dir;

	ret = tb_property_add_immediate(odl_tb5_property_dir, "prtcrevs", 1);
	if (ret)
		goto err_property_dir;

	ret = tb_property_add_immediate(odl_tb5_property_dir, "prtcstns", 0);
	if (ret)
		goto err_property_dir;

	ret = tb_register_property_dir(ODL_TB5_PROTOCOL_KEY,
				       odl_tb5_property_dir);
	if (ret) {
		pr_err("odl_tb5: failed to register property directory: %d\n",
		       ret);
		goto err_property_dir;
	}

	ret = odl_tb5_proto_register();
	if (ret) {
		pr_err("odl_tb5: protocol handler registration failed: %d\n",
		       ret);
		goto err_property_unreg;
	}

	ret = tb_register_service_driver(&odl_tb5_driver);
	if (ret) {
		pr_err("odl_tb5: service driver registration failed: %d\n",
		       ret);
		goto err_proto_unreg;
	}

	pr_info("odl_tb5: OdinLink TB5 driver loaded\n");
	return 0;

err_proto_unreg:
	odl_tb5_proto_unregister();
err_property_unreg:
	tb_unregister_property_dir(ODL_TB5_PROTOCOL_KEY,
				   odl_tb5_property_dir);
err_property_dir:
	tb_property_free_dir(odl_tb5_property_dir);
	odl_tb5_property_dir = NULL;
err_chardev_exit:
	odl_tb5_chardev_exit();
	return ret;
}

static void __exit odl_tb5_exit(void)
{
	tb_unregister_service_driver(&odl_tb5_driver);

	mutex_lock(&odl_tb5_devices_lock);
	if (!list_empty(&odl_tb5_devices_list))
		pr_warn("odl_tb5: device list not empty after driver unregister\n");
	mutex_unlock(&odl_tb5_devices_lock);

	odl_tb5_proto_unregister();
	tb_unregister_property_dir(ODL_TB5_PROTOCOL_KEY,
				   odl_tb5_property_dir);
	tb_property_free_dir(odl_tb5_property_dir);
	odl_tb5_chardev_exit();
	ida_destroy(&odl_tb5_ida);
	pr_info("odl_tb5: OdinLink TB5 driver unloaded\n");
}

module_init(odl_tb5_init);
module_exit(odl_tb5_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("OdinLink Team");
MODULE_DESCRIPTION("OdinLink Thunderbolt 5 DMA Ring Driver");
