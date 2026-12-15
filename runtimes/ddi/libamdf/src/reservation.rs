// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Stable host address reservations and explicit backing replacement.
//!
//! Native page-table ownership lives in rocddi. GPU reservation operations
//! remain unavailable until the native driver can replace subranges and report
//! checked removal; no queue advertises virtual-memory mutation today.

use crate::generated::amdf::*;
use crate::memory;
use crate::session::{AmdfSession, Device};
use crate::support::*;
use rocddi::memory::host;
use rocddi::memory::storage::{Owned, OwnerVec, RetainOnDrop, TryPush};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct Reservation {
    pub(crate) instance: *mut AmdfSession,
    /// Mutation and destruction are caller-serialized; queries read only the
    /// immutable fields outside this cell.
    mutation: UnsafeCell<ReservationMutation>,
    pub(crate) info: amdf_memory_reservation_access_info_t,
    pub(crate) children: AtomicU64,
}

/// Native state changed only by caller-serialized reservation operations.
struct ReservationMutation {
    /// Owned host VA reservation until terminal destruction.
    native: Option<host::HostReservation>,
    /// A partial native map failure prevents further replacements.
    failure: Option<u64>,
}

impl Reservation {
    /// Borrows mutation state after the caller excludes another mutation or
    /// destruction of this reservation. Immutable queries never access it.
    ///
    /// # Safety
    /// The caller serializes reservation mutation and destruction.
    #[allow(
        clippy::mut_from_ref,
        reason = "UnsafeCell holds caller-serialized native state beside lock-free immutable queries"
    )]
    unsafe fn mutation(&self) -> &mut ReservationMutation {
        // SAFETY: The C contract excludes another mutator, while the cell
        // permits this disjoint mutation beside immutable query borrows.
        unsafe { &mut *self.mutation.get() }
    }
}

fn capabilities() -> Result<amdf_memory_reservation_capabilities_t, u64> {
    let caps = host::capabilities()
        .map_err(|error| native(&error))?
        .reservation
        .ok_or(UNSUPPORTED)?;
    Ok(amdf_memory_reservation_capabilities_t {
        supported_access: AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
        required_access: AMDF_MEMORY_ACCESS_READ,
        supported_flags: AMDF_MEMORY_RESERVATION_FLAG_REQUIRE_COMMON_ADDRESS,
        address_domain_ordinal: AMDF_ADDRESS_DOMAIN_ORDINAL_NONE,
        maximum_byte_length: caps.maximum_size,
        reservation_granularity: caps.reservation_granularity,
        maximum_alignment: caps.maximum_alignment,
        mapping_granularity: caps.mapping_granularity,
        minimum_address: caps.minimum_address,
        maximum_address: caps.maximum_address,
        required_source_flags: AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE,
        ..Default::default()
    })
}

pub(crate) unsafe extern "C" fn host_capabilities(
    pointer: *mut amdf_instance_t,
    out: *mut amdf_memory_reservation_capabilities_t,
) -> u64 {
    boundary(|| unsafe {
        let instance = object(pointer.cast::<AmdfSession>())?;
        let out = output(out, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES)?;
        if instance.closing || !instance.native_session().is_current_process() {
            return Err(PRECONDITION);
        }
        out.publish(capabilities()?);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn device_capabilities(
    pointer: *mut amdf_device_t,
    _domain: u32,
    out: *mut amdf_memory_reservation_capabilities_t,
) -> u64 {
    boundary(|| unsafe {
        let _device = object(pointer.cast::<Device>())?;
        let _out = output(out, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES)?;
        Err(UNSUPPORTED)
    })
}

pub(crate) unsafe extern "C" fn create(
    pointer: *mut amdf_instance_t,
    info: *const amdf_memory_reservation_create_info_t,
    out: *mut *mut amdf_memory_reservation_t,
) -> u64 {
    boundary(|| unsafe {
        output_pointer(out)?;
        let instance = object(pointer.cast::<AmdfSession>())?;
        if instance.closing || !instance.native_session().is_current_process() {
            return Err(PRECONDITION);
        }
        let info = input(info, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO)?;
        if info.flags & !AMDF_MEMORY_RESERVATION_FLAG_REQUIRE_COMMON_ADDRESS != 0
            || info.byte_length == 0
            || info.access_count == 0
        {
            return Err(INVALID);
        }
        let accesses = array(info.accesses, info.access_count)?;
        if accesses.len() != 1 || !accesses[0].device.is_null() {
            return Err(UNSUPPORTED);
        }
        let access = accesses[0];
        let page = host::host_page_size().map_err(|error| native(&error))?;
        let caps = capabilities()?;
        if access.address_domain_ordinal != AMDF_ADDRESS_DOMAIN_ORDINAL_NONE
            || access.access & AMDF_MEMORY_ACCESS_READ == 0
            || access.access & !caps.supported_access != 0
            || info.byte_length % page != 0
            || info.byte_length > caps.maximum_byte_length
            || (info.minimum_alignment != 0
                && (!info.minimum_alignment.is_power_of_two()
                    || info.minimum_alignment > caps.maximum_alignment))
        {
            return Err(INVALID);
        }
        let slot = instance.owner_slot::<Reservation>()?;
        let native_owner = host::HostReservation::reserve(
            info.byte_length,
            info.minimum_alignment.max(page),
            access.mapping_granularity,
        )
        .map_err(|error| native(&error))?;
        let granularity = native_owner.info().mapping_granularity;
        let address = u64::try_from(native_owner.info().address).map_err(|_| RANGE)?;
        register(&instance.children)?;
        let owner = slot.write(Reservation {
            instance: pointer.cast(),
            mutation: UnsafeCell::new(ReservationMutation {
                native: Some(native_owner),
                failure: None,
            }),
            info: amdf_memory_reservation_access_info_t {
                ordinal: 0,
                mapping_access_ordinal: 0,
                address_domain_ordinal: AMDF_ADDRESS_DOMAIN_ORDINAL_NONE,
                access: access.access,
                address_kind: AMDF_MEMORY_ADDRESS_HOST,
                address,
                byte_length: info.byte_length,
                mapping_granularity: granularity,
                ..Default::default()
            },
            children: AtomicU64::new(0),
        });
        out.write(owner.into_raw().cast());
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn query_access_info(
    pointer: *mut amdf_memory_reservation_t,
    ordinal: u32,
    out: *mut amdf_memory_reservation_access_info_t,
) -> u64 {
    boundary(|| unsafe {
        let reservation = object(pointer.cast::<Reservation>())?;
        let out = output(out, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_ACCESS_INFO)?;
        if ordinal != 0 {
            return Err(RANGE);
        }
        out.publish_from(&raw const reservation.info);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn map(
    pointer: *mut amdf_memory_reservation_t,
    ordinal: u32,
    info: *const amdf_memory_map_info_t,
    out: *mut *mut amdf_host_mapping_t,
) -> u64 {
    boundary(|| unsafe {
        output_pointer(out)?;
        let reservation = object(pointer.cast::<Reservation>())?;
        (*reservation.instance).require_current_process()?;
        let map = input(info, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO)?;
        if ordinal != 0 {
            return Err(RANGE);
        }
        memory::map_reservation(pointer.cast(), reservation, map, out)
    })
}

unsafe fn validate_update(
    reservation: &Reservation,
    update: amdf_memory_mapping_update_t,
) -> Result<(), u64> {
    let granularity = reservation.info.mapping_granularity;
    if update.reserved != 0 {
        return Err(INVALID);
    }
    if rocddi::memory::constraints::CheckedRange::new(
        reservation.info.byte_length,
        update.target_byte_offset,
        update.byte_length,
        granularity,
        rocddi::memory::constraints::RangeTail::EndOfReservation,
    )
    .is_none()
    {
        return Err(RANGE);
    }
    if update.memory.is_null() {
        if update.access != 0 {
            return Err(INVALID);
        }
    } else if update.access & AMDF_MEMORY_ACCESS_READ == 0
        || update.access & !reservation.info.access != 0
    {
        return Err(UNSUPPORTED);
    }
    // The caller owns installed-state tracking. Validate both projections,
    // including the old source on detach, before the first native mutation.
    for (memory, ordinal, offset) in [
        (
            update.memory,
            update.memory_access_ordinal,
            update.source_byte_offset,
        ),
        (
            update.previous_memory,
            update.previous_memory_access_ordinal,
            update.previous_source_byte_offset,
        ),
    ] {
        if ordinal != 0 || (memory.is_null() && offset != 0) {
            return Err(INVALID);
        }
        if memory.is_null() {
            continue;
        }
        // SAFETY: Both declared sources remain live through the update.
        let (source, length) =
            unsafe { memory::host_mapping_source(memory, reservation.instance)? };
        range(offset, update.byte_length, length)?;
        if !source.is_remappable() || offset % granularity != 0 {
            return Err(UNSUPPORTED);
        }
    }
    Ok(())
}

pub(crate) unsafe extern "C" fn update(
    pointer: *mut amdf_memory_reservation_t,
    ordinal: u32,
    count: u32,
    updates: *const amdf_memory_mapping_update_t,
) -> u64 {
    boundary(|| unsafe {
        let reservation = object(pointer.cast::<Reservation>())?;
        (*reservation.instance).require_current_process()?;
        if ordinal != 0 {
            return Err(RANGE);
        }
        // SAFETY: The caller serializes updates and destruction.
        let mutation = reservation.mutation();
        if let Some(status) = mutation.failure {
            return Err(status);
        }
        let updates = array(updates, count)?;
        let mut sorted;
        let updates = if updates.is_sorted_by_key(|update| update.target_byte_offset) {
            updates
        } else {
            sorted =
                OwnerVec::try_with_allocator((*reservation.instance).host_allocator, updates.len())
                    .map_err(|_| EXHAUSTED)?;
            for update in updates {
                sorted.try_push(*update).map_err(|_| EXHAUSTED)?;
            }
            sorted
                .as_mut_slice()
                .sort_unstable_by_key(|update| update.target_byte_offset);
            sorted.as_slice()
        };
        let mut end = 0;
        for update in updates {
            validate_update(reservation, *update)?;
            if update.target_byte_offset < end {
                return Err(INVALID);
            }
            end = update.target_byte_offset + update.byte_length;
        }
        for update in updates {
            let result = if update.memory.is_null() {
                mutation
                    .native
                    .as_mut()
                    .ok_or(INTERNAL)?
                    .clear(update.target_byte_offset, update.byte_length)
            } else {
                let (source, _) = memory::host_mapping_source(update.memory, reservation.instance)?;
                mutation.native.as_mut().ok_or(INTERNAL)?.replace(
                    update.target_byte_offset,
                    update.byte_length,
                    source,
                    update.source_byte_offset,
                    update.access & AMDF_MEMORY_ACCESS_WRITE != 0,
                )
            };
            if let Err(error) = result {
                let status = native(&error);
                mutation.failure = Some(status);
                return Err(status);
            }
        }
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn detach(
    pointer: *mut amdf_memory_reservation_t,
    ordinal: u32,
) -> u64 {
    boundary(|| unsafe {
        let reservation = object(pointer.cast::<Reservation>())?;
        (*reservation.instance).require_current_process()?;
        if ordinal != 0 {
            return Err(RANGE);
        }
        // SAFETY: The caller serializes detach and destruction.
        let mutation = reservation.mutation();
        let result = mutation
            .native
            .as_mut()
            .ok_or(INTERNAL)?
            .clear(0, reservation.info.byte_length);
        if let Err(error) = result {
            let status = native(&error);
            mutation.failure.get_or_insert(status);
            return Err(status);
        }
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn destroy(pointer: *mut amdf_memory_reservation_t) -> u64 {
    boundary(|| unsafe {
        let reservation = object(pointer.cast::<Reservation>())?;
        (*reservation.instance).require_current_process()?;
        if reservation.children.load(Ordering::Acquire) != 0 {
            return Err(BUSY);
        }
        // SAFETY: Destruction is exclusive to every reservation use.
        let mut native_owner =
            RetainOnDrop::new(reservation.mutation().native.take().ok_or(INTERNAL)?);
        let result = native_owner.free().map_err(|error| native(&error));
        unregister(&(*reservation.instance).children);
        drop(Owned::from_raw(pointer.cast::<Reservation>()));
        if result.is_ok() {
            drop(native_owner.into_inner());
        }
        result
    })
}

pub(crate) unsafe extern "C" fn queue_update(
    queue: *mut amdf_kernel_queue_t,
    _reservation: *mut amdf_memory_reservation_t,
    _ordinal: u32,
    _count: u32,
    _updates: *const amdf_memory_mapping_update_t,
    out: *mut u64,
) -> u64 {
    boundary(|| {
        output_pointer(out)?;
        output_pointer(queue)?;
        Err(UNSUPPORTED)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::expect_used)]
    fn detach_does_not_erase_a_partial_updates_native_failure() {
        let parameters = amdf_instance_create_info_t {
            r#type: AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            structure_size: u32::try_from(size_of::<amdf_instance_create_info_t>())
                .expect("ABI size"),
            ..Default::default()
        };
        let access = amdf_memory_reservation_access_t {
            address_domain_ordinal: AMDF_ADDRESS_DOMAIN_ORDINAL_NONE,
            access: AMDF_MEMORY_ACCESS_READ,
            ..Default::default()
        };
        let info = amdf_memory_reservation_create_info_t {
            r#type: AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO,
            structure_size: u32::try_from(size_of::<amdf_memory_reservation_create_info_t>())
                .expect("ABI size"),
            byte_length: capabilities()
                .expect("host reservations")
                .reservation_granularity,
            access_count: 1,
            accesses: &raw const access,
            ..Default::default()
        };
        let mut instance = std::ptr::null_mut();
        let mut reservation = std::ptr::null_mut();
        let mut clear = amdf_memory_mapping_update_t {
            byte_length: info.byte_length,
            previous_source_byte_offset: info.byte_length,
            ..Default::default()
        };
        // SAFETY: The test owns both handles, serializes mutation, and drops
        // the reservation before the instance. No backing is installed.
        unsafe {
            assert_eq!(
                crate::session::create(&raw const parameters, &raw mut instance),
                0
            );
            assert_eq!(create(instance, &raw const info, &raw mut reservation), 0);
            assert_eq!(update(reservation, 0, 1, &raw const clear), INVALID);
            clear.previous_source_byte_offset = 0;
            assert_eq!(update(reservation, 0, 1, &raw const clear), 0);

            let error = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 0x0c;
            (*reservation.cast::<Reservation>()).mutation().failure = Some(error);
            assert_eq!(update(reservation, 0, 1, &raw const clear), error);
            assert_eq!(detach(reservation, 0), 0);
            assert_eq!(update(reservation, 0, 1, &raw const clear), error);
            assert_eq!(destroy(reservation), 0);
            assert_eq!(crate::session::destroy(instance), 0);
        }
    }
}
