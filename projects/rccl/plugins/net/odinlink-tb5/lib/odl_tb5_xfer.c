/* SPDX-License-Identifier: MIT */
/*
 * Copyright (c) OdinLink-Five contributors
 * https://github.com/Geramy/OdinLink-Five
 *
 * OdinLink Thunderbolt 5 - Data Transfer
 */
#include "odl_tb5_priv.h"
#include <odl_tb5/odl_tb5_ioctl.h>
#include <errno.h>
#include <sys/ioctl.h>

int odl_tb5_swap_tx(odl_tb5_t handle)
{
	if (!handle)
		return -EINVAL;

	if (ioctl(handle->fd, ODL_TB5_IOCTL_SWAP_TX_BUF) < 0)
		return -errno;

	handle->tx_back = 1 - handle->tx_back;
	return 0;
}

int odl_tb5_swap_rx(odl_tb5_t handle)
{
	if (!handle)
		return -EINVAL;

	if (ioctl(handle->fd, ODL_TB5_IOCTL_SWAP_RX_BUF) < 0)
		return -errno;

	handle->rx_back = 1 - handle->rx_back;
	return 0;
}
