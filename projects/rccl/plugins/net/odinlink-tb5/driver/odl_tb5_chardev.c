// SPDX-License-Identifier: MIT
/*
 * OdinLink Thunderbolt 5 - Character Device Interface
 *
 * Provides the /dev/odl_tb5_N nodes for userspace access via stream ioctls,
 * legacy double-buffer ioctls, and mmap.
 * Part of the odl_tb5.ko multi-file module alongside:
 *   odl_tb5_service.c   - Thunderbolt service probe / remove
 *   odl_tb5_ring_dma.c  - NHI ring allocation, DMA frame pool, TX/RX workers
 *   odl_tb5_proto.c     - OdinLink login/logout handshake protocol
 */

#include <linux/uaccess.h>

#include "odl_tb5_core.h"

static dev_t odl_tb5_devt;
static struct class *odl_tb5_class;

static int odl_tb5_open(struct inode *inode, struct file *filp)
{
	struct odl_tb5_device *dev = NULL, *d;
	struct odl_tb5_file_ctx *ctx;

	/* Find the device by minor under the list lock and take a reference,
	 * so a concurrent remove cannot free it under the open file. */
	mutex_lock(&odl_tb5_devices_lock);
	list_for_each_entry(d, &odl_tb5_devices_list, list) {
		if (d->index == iminor(inode) && !atomic_read(&d->removing)) {
			dev = d;
			kref_get(&dev->kref);
			break;
		}
	}
	mutex_unlock(&odl_tb5_devices_lock);
	if (!dev)
		return -ENODEV;

	ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx) {
		odl_tb5_dev_put(dev);
		return -ENOMEM;
	}

	ctx->dev = dev;
	INIT_LIST_HEAD(&ctx->streams);
	spin_lock_init(&ctx->lock);

	filp->private_data = ctx;
	atomic_inc(&dev->open_count);

	return 0;
}

static int odl_tb5_release(struct inode *inode, struct file *filp)
{
	struct odl_tb5_file_ctx *ctx = filp->private_data;
	struct odl_tb5_device *dev = ctx->dev;
	struct odl_tb5_stream *stream;

	/* Crash-safe cleanup: destroy all streams owned by this fd. A stream
	 * leaves ctx->streams under stream_lock when it is destroyed, so one
	 * found there under that lock is still live; a remove may destroy it
	 * concurrently, which odl_tb5_stream_destroy() tolerates. */
	for (;;) {
		mutex_lock(&dev->stream_lock);
		spin_lock(&ctx->lock);
		stream = list_first_entry_or_null(&ctx->streams,
						  struct odl_tb5_stream,
						  owner_list);
		if (stream)
			kref_get(&stream->refcount);
		spin_unlock(&ctx->lock);
		mutex_unlock(&dev->stream_lock);
		if (!stream)
			break;
		odl_tb5_stream_destroy(stream);
		odl_tb5_stream_put(stream);
	}

	kfree(ctx);
	atomic_dec(&dev->open_count);
	odl_tb5_dev_put(dev);

	return 0;
}

/* Look up a stream that belongs to this fd. Streams are shared on the device,
 * but only their opener may use them. */
static struct odl_tb5_stream *odl_tb5_ctx_stream(struct odl_tb5_file_ctx *ctx,
						 u8 stream_id)
{
	struct odl_tb5_stream *stream;

	stream = odl_tb5_stream_lookup(ctx->dev, stream_id);
	if (!stream)
		return ERR_PTR(-ENOENT);
	if (stream->owner != ctx) {
		odl_tb5_stream_put(stream);
		return ERR_PTR(-EPERM);
	}
	return stream;
}

static long odl_tb5_ioctl(struct file *filp, unsigned int cmd,
			   unsigned long arg)
{
	struct odl_tb5_file_ctx *ctx = filp->private_data;
	struct odl_tb5_device *dev = ctx->dev;
	void __user *uarg = (void __user *)arg;

	if (atomic_read(&dev->removing))
		return -ENODEV;

	switch (cmd) {

	/* ── Stream ioctls ──────────────────────────────────────────── */

	case ODL_TB5_IOCTL_STREAM_OPEN: {
		struct odl_tb5_stream_req req;
		struct odl_tb5_stream *stream;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_stream_create(dev, ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		req.stream_id = stream->id;
		if (copy_to_user(uarg, &req, sizeof(req))) {
			odl_tb5_stream_destroy(stream);
			odl_tb5_stream_put(stream);
			return -EFAULT;
		}

		odl_tb5_stream_put(stream);
		return 0;
	}

	case ODL_TB5_IOCTL_STREAM_CLOSE: {
		struct odl_tb5_stream_req req;
		struct odl_tb5_stream *stream;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		/* A concurrent close may have destroyed it first */
		ret = odl_tb5_stream_destroy(stream) ? 0 : -ENOENT;
		odl_tb5_stream_put(stream);
		return ret;
	}

	case ODL_TB5_IOCTL_STREAM_SEND: {
		struct odl_tb5_stream_xfer req;
		struct odl_tb5_stream *stream;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		ret = odl_tb5_stream_send(stream, req.dst_id,
					  (const void __user *)req.data,
					  req.len);
		odl_tb5_stream_put(stream);
		return ret;
	}

	case ODL_TB5_IOCTL_STREAM_RECV: {
		struct odl_tb5_stream_xfer req;
		struct odl_tb5_stream *stream;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		ret = odl_tb5_stream_recv(stream,
					  (void __user *)req.data,
					  req.len,
					  &req.src_id,
					  &req.actual_len,
					  req.flags);
		odl_tb5_stream_put(stream);

		if (ret)
			return ret;

		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_STREAM_WAIT_TX: {
		struct odl_tb5_stream_wait req;
		struct odl_tb5_stream *stream;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		ret = odl_tb5_stream_wait_tx(stream, req.timeout_ms);
		odl_tb5_stream_put(stream);
		return ret;
	}

	case ODL_TB5_IOCTL_STREAM_WAIT_RX: {
		struct odl_tb5_stream_wait req;
		struct odl_tb5_stream *stream;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		ret = odl_tb5_stream_wait_rx(stream, req.timeout_ms);
		odl_tb5_stream_put(stream);
		return ret;
	}

	case ODL_TB5_IOCTL_STREAM_BIND: {
		struct odl_tb5_stream_bind req;
		struct odl_tb5_stream *stream;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		if (req.peer_id == ODL_TB5_STREAM_ID_CTRL)
			return -EINVAL;

		stream = odl_tb5_ctx_stream(ctx, req.stream_id);
		if (IS_ERR(stream))
			return PTR_ERR(stream);

		odl_tb5_stream_bind(stream, req.peer_id);
		odl_tb5_stream_put(stream);
		return 0;
	}

	/* ── Legacy ioctls ──────────────────────────────────────────── */

	case ODL_TB5_IOCTL_POLL_COMPLETION: {
		struct odl_tb5_completion comp;

		comp.tx_completed = atomic_read(&dev->tx.completed);
		comp.rx_completed = atomic_read(&dev->rx.completed);
		comp.tx_submitted = atomic_read(&dev->tx.submitted);
		comp.rx_submitted = atomic_read(&dev->rx.submitted);

		if (copy_to_user(uarg, &comp, sizeof(comp)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_WAIT_TX: {
		struct odl_tb5_completion comp;
		long ret;

		ret = wait_event_interruptible_timeout(dev->tx.waitq,
			atomic_read(&dev->tx.completed) > 0,
			msecs_to_jiffies(30000));
		if (ret == 0)
			return -ETIMEDOUT;
		if (ret < 0)
			return ret;

		comp.tx_completed = atomic_xchg(&dev->tx.completed, 0);
		comp.rx_completed = atomic_read(&dev->rx.completed);
		comp.tx_submitted = atomic_read(&dev->tx.submitted);
		comp.rx_submitted = atomic_read(&dev->rx.submitted);

		if (copy_to_user(uarg, &comp, sizeof(comp)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_WAIT_RX: {
		struct odl_tb5_completion comp;
		long ret;

		ret = wait_event_interruptible_timeout(dev->rx.waitq,
			atomic_read(&dev->rx.completed) > 0,
			msecs_to_jiffies(30000));
		if (ret == 0)
			return -ETIMEDOUT;
		if (ret < 0)
			return ret;

		comp.rx_completed = atomic_xchg(&dev->rx.completed, 0);
		comp.tx_completed = atomic_read(&dev->tx.completed);
		comp.tx_submitted = atomic_read(&dev->tx.submitted);
		comp.rx_submitted = atomic_read(&dev->rx.submitted);

		if (copy_to_user(uarg, &comp, sizeof(comp)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_GET_PEER: {
		struct odl_tb5_peer_info info;

		memset(&info, 0, sizeof(info));

		if (dev->xd && dev->xd->remote_uuid)
			memcpy(info.uuid, dev->xd->remote_uuid, 16);

		if (dev->xd) {
			info.link_speed = dev->xd->link_speed;
			info.link_width = dev->xd->link_width;
		}

		info.state = dev->state;

		if (dev->xd && dev->xd->vendor_name)
			strscpy(info.vendor_name, dev->xd->vendor_name,
				sizeof(info.vendor_name));

		if (dev->xd && dev->xd->device_name)
			strscpy(info.device_name, dev->xd->device_name,
				sizeof(info.device_name));

		if (copy_to_user(uarg, &info, sizeof(info)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_GET_LINK_INFO: {
		struct odl_tb5_link_info info;

		memset(&info, 0, sizeof(info));

		if (dev->xd && dev->xd->local_uuid)
			memcpy(info.local_uuid, dev->xd->local_uuid, 16);

		if (dev->xd && dev->xd->remote_uuid)
			memcpy(info.peer_uuid, dev->xd->remote_uuid, 16);

		if (dev->xd) {
			info.link_speed = dev->xd->link_speed;
			info.link_width = dev->xd->link_width;
		}

		info.state = dev->state;

		if (dev->xd && dev->xd->vendor_name)
			strscpy(info.vendor_name, dev->xd->vendor_name,
				sizeof(info.vendor_name));

		if (dev->xd && dev->xd->device_name)
			strscpy(info.device_name, dev->xd->device_name,
				sizeof(info.device_name));

		if (copy_to_user(uarg, &info, sizeof(info)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_GET_BUF_INFO: {
		struct odl_tb5_buf_info info;

		info.tx_buf_size  = dev->tx.bufs[0].size;
		info.rx_buf_size  = dev->rx.bufs[0].size;
		info.tx_buf_count = ODL_TB5_NUM_BUFFERS;
		info.rx_buf_count = ODL_TB5_NUM_BUFFERS;

		if (copy_to_user(uarg, &info, sizeof(info)))
			return -EFAULT;

		return 0;
	}

	case ODL_TB5_IOCTL_SWAP_TX_BUF:
		spin_lock(&dev->tx.lock);
		swap(dev->tx.front, dev->tx.back);
		dev->tx.swapped_since_post = true;
		spin_unlock(&dev->tx.lock);
		return 0;

	case ODL_TB5_IOCTL_SWAP_RX_BUF:
		spin_lock(&dev->rx.lock);
		swap(dev->rx.front, dev->rx.back);
		dev->rx.swapped_since_post = true;
		spin_unlock(&dev->rx.lock);
		return 0;

	default:
		return -ENOTTY;
	}
}

static int odl_tb5_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct odl_tb5_file_ctx *fctx = filp->private_data;
	struct odl_tb5_device *dev = fctx->dev;
	unsigned long mmap_offset;
	struct odl_tb5_dma_buf *buf;
	struct device *dma_dev;
	size_t vma_size;

	if (atomic_read(&dev->removing))
		return -ENODEV;

	mmap_offset = vma->vm_pgoff << PAGE_SHIFT;

	switch (mmap_offset) {
	case ODL_TB5_MMAP_TX_BUF0:
		buf = &dev->tx.bufs[0];
		break;
	case ODL_TB5_MMAP_TX_BUF1:
		buf = &dev->tx.bufs[1];
		break;
	case ODL_TB5_MMAP_RX_BUF0:
		buf = &dev->rx.bufs[0];
		break;
	case ODL_TB5_MMAP_RX_BUF1:
		buf = &dev->rx.bufs[1];
		break;
	default:
		return -EINVAL;
	}

	vma_size = vma->vm_end - vma->vm_start;
	if (vma_size > buf->size)
		return -EINVAL;

	vma->vm_pgoff = 0;

	dma_dev = tb_ring_dma_device(dev->tx.ring);

	return dma_mmap_coherent(dma_dev, vma, buf->virt, buf->phys,
				 buf->size);
}

static const struct file_operations odl_tb5_fops = {
	.owner		= THIS_MODULE,
	.open		= odl_tb5_open,
	.release	= odl_tb5_release,
	.unlocked_ioctl	= odl_tb5_ioctl,
	.mmap		= odl_tb5_mmap,
};

int odl_tb5_chardev_create(struct odl_tb5_device *dev)
{
	int ret;

	dev->devt = MKDEV(MAJOR(odl_tb5_devt), dev->index);

	/* Allocated apart from dev: open files keep the cdev until their last
	 * fput, and dev itself until their release. */
	dev->cdev = cdev_alloc();
	if (!dev->cdev)
		return -ENOMEM;
	dev->cdev->ops = &odl_tb5_fops;
	dev->cdev->owner = THIS_MODULE;

	ret = cdev_add(dev->cdev, dev->devt, 1);
	if (ret) {
		pr_err("odl_tb5: cdev_add failed for index %d: %d\n",
		       dev->index, ret);
		kobject_put(&dev->cdev->kobj);
		dev->cdev = NULL;
		return ret;
	}

	dev->dev = device_create(odl_tb5_class, NULL, dev->devt, dev,
				 "%s_%d", ODL_TB5_DEVICE_NAME, dev->index);
	if (IS_ERR(dev->dev)) {
		ret = PTR_ERR(dev->dev);
		pr_err("odl_tb5: device_create failed for index %d: %d\n",
		       dev->index, ret);
		goto err_cdev_del;
	}

	return 0;

err_cdev_del:
	cdev_del(dev->cdev);
	dev->cdev = NULL;
	return ret;
}

void odl_tb5_chardev_destroy(struct odl_tb5_device *dev)
{
	if (!dev->cdev)
		return;
	device_destroy(odl_tb5_class, dev->devt);
	cdev_del(dev->cdev);
	dev->cdev = NULL;
}

int odl_tb5_chardev_init(void)
{
	int ret;

	ret = alloc_chrdev_region(&odl_tb5_devt, 0, ODL_TB5_MAX_DEVICES,
				  ODL_TB5_DEVICE_NAME);
	if (ret) {
		pr_err("odl_tb5: alloc_chrdev_region failed: %d\n", ret);
		return ret;
	}

	odl_tb5_class = class_create_compat(ODL_TB5_DEVICE_NAME);
	if (IS_ERR(odl_tb5_class)) {
		ret = PTR_ERR(odl_tb5_class);
		pr_err("odl_tb5: class_create failed: %d\n", ret);
		goto err_unregister;
	}

	return 0;

err_unregister:
	unregister_chrdev_region(odl_tb5_devt, ODL_TB5_MAX_DEVICES);
	return ret;
}

void odl_tb5_chardev_exit(void)
{
	class_destroy(odl_tb5_class);
	unregister_chrdev_region(odl_tb5_devt, ODL_TB5_MAX_DEVICES);
}
