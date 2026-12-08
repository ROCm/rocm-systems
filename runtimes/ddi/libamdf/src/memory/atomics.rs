// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Shader transactions and the scope shared by two sites on one backing.

use super::*;

const LOAD_STORE: u64 = AMDF_ATOMIC_OPERATION_LOAD | AMDF_ATOMIC_OPERATION_STORE;
// Native shader integer operations. Subtraction is lowered to ADD or CAS.
const INTEGER: u64 = LOAD_STORE
    | AMDF_ATOMIC_OPERATION_ADD
    | AMDF_ATOMIC_OPERATION_AND
    | AMDF_ATOMIC_OPERATION_OR
    | AMDF_ATOMIC_OPERATION_XOR
    | AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE
    | AMDF_ATOMIC_OPERATION_EXCHANGE
    | AMDF_ATOMIC_OPERATION_FETCH_ADD
    | AMDF_ATOMIC_OPERATION_FETCH_AND
    | AMDF_ATOMIC_OPERATION_FETCH_OR
    | AMDF_ATOMIC_OPERATION_FETCH_XOR;

fn permitted(access: u32) -> u64 {
    match access & (AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE) {
        0 => 0,
        AMDF_MEMORY_ACCESS_READ => AMDF_ATOMIC_OPERATION_LOAD | AMDF_ATOMIC_OPERATION_WAIT,
        AMDF_MEMORY_ACCESS_WRITE => AMDF_ATOMIC_OPERATION_STORE,
        _ => u64::MAX,
    }
}

/// Both word widths share this conservative KFD qualification. In particular,
/// coherent memory alone does not establish support for PCI Express atomic operations.
#[derive(Clone, Copy, Default)]
pub(super) struct AtomicSite {
    device: Option<[u8; 16]>,
    device_ops: u64,
    system_ops: u64,
}

impl AtomicSite {
    pub(super) fn program(
        endpoint: &rocddi::topology::Endpoint,
        class: u32,
        flags: u64,
        access: u32,
    ) -> Self {
        // The compiler target can group several GC revisions (e.g. gfx942).
        // Qualify forwarding only with an exact graphics core IP identity.
        let Some((major @ 9..=12, minor, revision)) = endpoint.gpu().and_then(|gpu| gpu.gc_ip)
        else {
            return Self::default();
        };
        let system = class == AMDF_MEMORY_CLASS_SYSTEM;
        let modern_cdna = major == 9 && (minor, revision) >= (4, 3);
        // All admitted SYSTEM mappings use UC or USERPTR. Older cores can
        // forward their atomic transactions off device.
        let integer = major == 12
            || modern_cdna
            || (!system && flags & AMDF_MEMORY_FLAG_DEVICE_UNCACHED == 0);
        let mask = permitted(access);
        Self {
            device: Some(endpoint.id),
            device_ops: (if integer { INTEGER } else { LOAD_STORE }) & mask,
            system_ops: if system && flags & AMDF_MEMORY_FLAG_HOST_COHERENT != 0 {
                LOAD_STORE & mask
            } else {
                0
            },
        }
    }

    pub(super) fn host(kind: u32, properties: u32, access: u32) -> Self {
        if kind == AMDF_MEMORY_SITE_KIND_HOST && properties == HOST_WB {
            Self {
                system_ops: (LOAD_STORE | AMDF_ATOMIC_OPERATION_WAIT) & permitted(access),
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }

    pub(super) fn operations(self) -> amdf_memory_atomic_capabilities_t {
        amdf_memory_atomic_capabilities_t {
            device_scope_32: self.device_ops,
            device_scope_64: self.device_ops,
            system_scope_32: self.system_ops,
            system_scope_64: self.system_ops,
            ..Default::default()
        }
    }

    pub(super) fn pair(mut self, mut peer: Self) -> (u32, amdf_memory_pair_atomics_t) {
        let mut reach = AMDF_ATOMIC_SCOPE_NONE;
        if self.device == peer.device && self.device_ops != 0 && peer.device_ops != 0 {
            reach = AMDF_ATOMIC_SCOPE_DEVICE;
        } else {
            self.device_ops = 0;
            peer.device_ops = 0;
        }
        if (self.device.is_some() || peer.device.is_some())
            && self.system_ops != 0
            && peer.system_ops != 0
        {
            reach = AMDF_ATOMIC_SCOPE_SYSTEM;
        } else {
            self.system_ops = 0;
            peer.system_ops = 0;
        }
        (
            reach,
            amdf_memory_pair_atomics_t {
                producer: self.operations(),
                consumer: peer.operations(),
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_devices_share_only_the_system_cells() {
        let producer = AtomicSite {
            device: Some([1; 16]),
            device_ops: INTEGER,
            system_ops: LOAD_STORE,
        };
        let same = producer.pair(producer);
        assert_eq!(same.0, AMDF_ATOMIC_SCOPE_SYSTEM);
        assert_eq!(same.1.producer.device_scope_64, INTEGER);
        let peer = AtomicSite {
            device: Some([2; 16]),
            ..producer
        };
        let (scope, pair) = producer.pair(peer);
        assert_eq!(scope, AMDF_ATOMIC_SCOPE_SYSTEM);
        assert_eq!(pair.producer.device_scope_32, 0);
        assert_eq!(pair.consumer.device_scope_64, 0);
        assert_eq!(pair.producer.system_scope_64, LOAD_STORE);
        assert_eq!(pair.consumer.system_scope_32, LOAD_STORE);
        let local = AtomicSite {
            system_ops: 0,
            ..producer
        };
        assert_eq!(local.pair(producer).0, AMDF_ATOMIC_SCOPE_DEVICE);
        assert_eq!(local.pair(peer).0, AMDF_ATOMIC_SCOPE_NONE);
    }

    #[test]
    fn permissions_and_host_cacheability_limit_each_side() {
        let device = AtomicSite {
            device: Some([1; 16]),
            device_ops: INTEGER & permitted(AMDF_MEMORY_ACCESS_WRITE),
            system_ops: LOAD_STORE & permitted(AMDF_MEMORY_ACCESS_WRITE),
        };
        let host = |kind, properties| AtomicSite::host(kind, properties, AMDF_MEMORY_MAP_FLAG_READ);
        let (scope, pair) = device.pair(host(AMDF_MEMORY_SITE_KIND_HOST, HOST_WB));
        assert_eq!(scope, AMDF_ATOMIC_SCOPE_SYSTEM);
        assert_eq!(pair.producer.system_scope_32, AMDF_ATOMIC_OPERATION_STORE);
        assert_eq!(
            pair.consumer.system_scope_64,
            AMDF_ATOMIC_OPERATION_LOAD | AMDF_ATOMIC_OPERATION_WAIT
        );
        for peer in [
            host(AMDF_MEMORY_SITE_KIND_HOST, HOST_WC),
            host(AMDF_MEMORY_SITE_KIND_FILE_IO, HOST_WB),
        ] {
            assert_eq!(device.pair(peer).0, AMDF_ATOMIC_SCOPE_NONE);
        }
    }
}
