// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Linux descriptor and memory interop for the AMDF frontend.

use crate::generated::amdf::{
    AMDF_ENDPOINT_NATIVE_IDENTITY_TYPE_LINUX_DEVICE, amdf_endpoint_native_identity_t,
    amdf_endpoint_native_identity_t__value, amdf_endpoint_native_identity_t__value__linux_device,
};
use rocddi::topology::Endpoint;
use rocddi::topology::platform::linux::{host_numa_node as native_host_numa_node, kfd_drm_info};

/// Linux reports total RAM and reclaimable allocation headroom in KiB.
pub(crate) fn host_memory_observation() -> Result<(u64, u64), u64> {
    use crate::support::INTERNAL;

    let contents = std::fs::read_to_string("/proc/meminfo").map_err(|error| {
        error
            .raw_os_error()
            .and_then(|n| u32::try_from(n).ok())
            .map_or(INTERNAL, |n| {
                (u64::from(crate::generated::amdf::AMDF_STATUS_DOMAIN_ERRNO) << 32) | u64::from(n)
            })
    })?;
    let bytes = |key: &str| {
        contents
            .lines()
            .find_map(|line| {
                line.strip_prefix(key)?
                    .trim()
                    .strip_suffix(" kB")?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(1024)
            })
            .ok_or(INTERNAL)
    };
    let capacity = bytes("MemTotal:")?;
    if capacity == 0 {
        return Err(INTERNAL);
    }
    Ok((capacity, bytes("MemAvailable:")?.min(capacity)))
}

pub(crate) fn render_supported(endpoint: &Endpoint) -> bool {
    kfd_drm_info(endpoint)
        .and_then(|info| info.render_minor)
        .is_some()
}

pub(crate) fn host_numa_node(endpoint: &Endpoint) -> u32 {
    native_host_numa_node(endpoint).unwrap_or(u32::MAX)
}

pub(crate) fn native_identity(endpoint: &Endpoint) -> amdf_endpoint_native_identity_t {
    kfd_drm_info(endpoint)
        .and_then(|info| info.render_minor)
        .map_or_else(amdf_endpoint_native_identity_t::default, |minor| {
            amdf_endpoint_native_identity_t {
                r#type: AMDF_ENDPOINT_NATIVE_IDENTITY_TYPE_LINUX_DEVICE,
                value: amdf_endpoint_native_identity_t__value {
                    linux_device: amdf_endpoint_native_identity_t__value__linux_device {
                        // Linux reserves character-device major 226 for DRM.
                        major: 226,
                        minor,
                    },
                },
            }
        })
}
