// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Exercise public Linux interop with real descriptor and reservation ownership.
//! The scripted driver supplies only GPU-side results.

use super::*;
use crate::device::Device;
use crate::driver::{DriverInstance, linux_kfd::drm};
use crate::memory::device::{VirtualAddress, VirtualMemoryPlacement};
use crate::memory::interop::linux as api;
use crate::session::{DriverContextLifetime, RetirementOutcome, Session};

fn session(driver: LinuxKfdDriver) -> Session {
    Session::from_drivers(
        vec![DriverInstance::LinuxKfd(shared(driver))],
        DriverContextLifetime::Session,
    )
    .unwrap()
}

fn activate(session: &Session, vm: &Shared<DeviceVm>) -> Device {
    let driver = session.installed_drivers().unwrap()[0].linux_kfd().unwrap();
    activated_device(driver.clone(), vm)
}

fn ipc_handle() -> KfdIpcMemoryHandle {
    KfdIpcMemoryHandle {
        words: [1, 2, 3, 4, IPC_APERTURE_DGPU, 0, 16, 42],
    }
}

#[test]
fn foreign_wrappers_for_the_same_vm_cannot_share_session_authority() {
    let fixture = Fixture::new([]);
    let file = backing_file(65536);
    let first = session(LinuxKfdDriver::new());
    let second = session(LinuxKfdDriver::new());
    let owner = activate(&first, &fixture.vm);
    let foreign = activate(&second, &fixture.vm);
    let devices = [&owner, &foreign];
    let value = [0x42; 16];
    let memory = drm::with_script(
        [drm::TestCall::ImportFabric {
            value,
            file: file.try_clone().unwrap(),
        }],
        || api::import_fabric_virtual_memory(&owner, value).unwrap(),
    );
    let range = VirtualAddress::reserve(&[&foreign], 65536, 65536, 0).unwrap();
    let address = range.info().address;
    let read = DeviceAccess::READ;
    for error in [
        memory
            .map_host(&range, address, 0, 65536, read)
            .err()
            .unwrap(),
        foreign
            .map_virtual_memory(&memory, &range, address, 0, 65536, read)
            .err()
            .unwrap(),
        api::import_graphics_dma_buf(&first, &[], file.as_fd(), 0)
            .err()
            .unwrap(),
        api::import_graphics_dma_buf(&first, &devices, file.as_fd(), 0)
            .err()
            .unwrap(),
        api::import_system_dma_buf(
            &first,
            &[],
            file.as_raw_fd(),
            0,
            1,
            65536,
            DeviceAccess::READ,
        )
        .err()
        .unwrap(),
        api::import_system_dma_buf(
            &first,
            &devices,
            file.as_raw_fd(),
            0,
            1,
            65536,
            DeviceAccess::READ,
        )
        .err()
        .unwrap(),
        api::import_kfd_ipc_memory(&first, &[&owner], &devices, ipc_handle(), 32)
            .err()
            .unwrap(),
        api::import_kfd_ipc_memory(&first, &devices, &[&owner], ipc_handle(), 32)
            .err()
            .unwrap(),
        VirtualAddress::reserve(&devices, 65536, 65536, 0)
            .err()
            .unwrap(),
    ] {
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
    assert!(!api::supports_system_dma_buf_import(&owner));
    fixture.exhausted();
}

#[test]
fn ipc_reexport_and_file_transfer_end_at_session_retirement_but_cleanup_remains_available() {
    let file = backing_file(65536);
    let flags = uapi::VRAM | uapi::WRITABLE;
    let fixture = Fixture::with_flags(
        [
            Reply::IpcImport(17, 0, flags, None),
            Reply::Map(0, 1, None),
            Reply::IpcExport([1, 2, 3, 4], None),
            Reply::Ais(
                uapi::AisInput {
                    handle: 17,
                    handle_offset: 32,
                    file_offset: 9,
                    size: 64,
                    operation: uapi::AIS_READ,
                    descriptor: file.as_raw_fd(),
                },
                uapi::AisOutput {
                    size_copied: 48,
                    status: -errno::EIO,
                    pad: 0,
                },
                None,
            ),
            Reply::Unmap(0, 1, None),
            Reply::Free(None),
        ],
        flags,
    );
    let mut session = session(LinuxKfdDriver::new());
    let device = activate(&session, &fixture.vm);
    let mut allocation =
        api::import_kfd_ipc_memory(&session, &[&device], &[&device], ipc_handle(), 96).unwrap();
    assert!(allocation.originates_from(&device));
    assert_eq!(
        api::export_kfd_ipc_memory(&allocation).unwrap().words,
        ipc_handle().words
    );
    let progress = api::ais_transfer(
        &allocation,
        file.as_raw_fd(),
        32,
        64,
        9,
        AisFileOperation::Read,
    )
    .unwrap();
    assert_eq!((progress.size_copied, progress.status), (48, -errno::EIO));

    session.begin_retirement().unwrap();
    assert_eq!(
        api::export_kfd_ipc_memory(&allocation)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Unsupported
    );
    assert!(matches!(session.try_close(), RetirementOutcome::Busy));
    allocation.free().unwrap();
    drop(allocation);
    drop(device);
    assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    fixture.exhausted();
}

#[test]
fn imported_subrange_and_graphics_view_share_a_file_but_have_independent_native_lifetimes() {
    let file = backing_file(2 * 65536);
    let id = os_file::dma_buf_file_info(&file).unwrap().physical_id;
    let fixture = Fixture::new([
        Reply::DmaBufInfo(2 * 65536, 42, uapi::GTT, &[], None),
        Reply::ImportDmaBuf(17, 42, None),
        Reply::Map(0, 1, None),
        Reply::ExportDmaBuf(file.try_clone().unwrap().into_raw_fd(), None),
        Reply::Unmap(0, 1, None),
        Reply::Free(None),
        Reply::DmaBufInfo(2 * 65536, 42, uapi::GTT, &[4, 3, 2, 1], None),
        Reply::ImportDmaBuf(17, 42, None),
        Reply::Map(0, 1, None),
        Reply::Unmap(0, 1, None),
        Reply::Free(None),
    ]);
    let session = session(LinuxKfdDriver::new());
    let device = activate(&session, &fixture.vm);
    let permissions = DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE;
    let mut subrange =
        api::import_dma_buf(&device, file.as_fd(), 65536, 7, 65536, permissions).unwrap();
    drop(file);
    let export = api::export_dma_buf(&subrange).unwrap();
    assert_eq!(export.info().source_offset, 65536);
    assert_eq!(export.info().physical_backing_id, id);
    assert_eq!(subrange.info().size, 7);
    subrange.free().unwrap();

    let mut graphics =
        api::import_graphics_dma_buf(&session, &[&device], export.as_fd(), 0).unwrap();
    drop(export);
    assert_eq!(graphics.info().size, 2 * 65536);
    assert_eq!(graphics.info().physical_backing_id, id);
    assert_eq!(graphics.metadata(), &[4, 3, 2, 1]);
    assert_eq!(
        graphics.device_address(&device).unwrap(),
        graphics.info().device_address
    );
    graphics.free().unwrap();
    fixture.exhausted();
}

#[test]
fn host_and_device_views_share_an_address_but_retire_independently() {
    use drm::TestCall::*;
    let page = os_memory::page_size().unwrap() as u64;
    let file = backing_file(2 * page);
    let fixture = Fixture::new([Reply::DmaBufInfo(2 * page, 42, uapi::GTT, &[], None)]);
    let driver = LinuxKfdDriver::new();
    assert!(driver.local.kfd.set(fixture.vm.kfd_owner()).is_ok());
    let mut owner = session(driver);
    let device = activate(&owner, &fixture.vm);
    let mut memory = api::import_virtual_memory(&owner, file.as_fd()).unwrap();
    drop(file);
    assert_eq!(
        memory.info().placement,
        Some(VirtualMemoryPlacement::System)
    );
    let mut range = VirtualAddress::reserve(&[&device], page, page, 0).unwrap();
    let address = range.info().address;
    let read = DeviceAccess::READ;
    // A rejected host protection must give its interval back.
    assert!(
        memory
            .map_host(&range, address, page, page, DeviceAccess::EXECUTE)
            .is_err()
    );
    let mut host = memory.map_host(&range, address, page, page, read).unwrap();
    assert_eq!(
        memory
            .map_host(&range, address, 0, page, read)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Busy
    );
    assert_eq!(host.diagnostic_memory().unwrap().address(), address);
    host.set_permissions(read | DeviceAccess::WRITE).unwrap();

    let map = || device.map_virtual_memory(&memory, &range, address, page, page, read);
    // A failure before submission must give its GEM and interval back too.
    drm::with_script(
        [
            ImportGem(11),
            FailCreateSyncobj(errno::ENOMEM),
            CloseGem(Ok(())),
        ],
        || {
            assert_eq!(map().err().unwrap().kind(), ErrorKind::ResourceExhausted);
        },
    );
    let mut gpu = drm::with_script(
        [ImportGem(12), CreateSyncobj(7), Map(Ok(())), Wait(Ok(()))],
        || map().unwrap(),
    );
    assert_eq!(map().err().unwrap().kind(), ErrorKind::Busy);
    owner.begin_retirement().unwrap();
    assert_eq!(
        host.set_permissions(read).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    host.free().unwrap();
    assert_eq!(
        host.diagnostic_memory().err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        host.set_permissions(read).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    drm::with_script([Unmap(Ok(())), Wait(Err(errno::EIO))], || {
        assert!(gpu.free().is_err());
    });
    assert_eq!(range.free().unwrap_err().kind(), ErrorKind::Busy);
    assert_eq!(memory.free().unwrap_err().kind(), ErrorKind::Busy);
    drm::with_script([Wait(Ok(())), CloseGem(Ok(())), DestroySyncobj], || {
        gpu.free().unwrap();
        fixture
            .vm
            .vmem
            .lock()
            .unwrap()
            .close(fixture.vm.render().unwrap())
            .unwrap();
    });
    memory.free().unwrap();
    range.free().unwrap();
    drop((gpu, host, device, range, memory));
    fixture.exhausted();
    drop(fixture);
    assert!(matches!(owner.try_close(), RetirementOutcome::Closed));
}

#[test]
fn fabric_transport_preserves_all_handle_bytes_and_transfers_file_ownership() {
    use drm::TestCall::{ExportFabric, ImportFabric};
    let fixture = Fixture::new([]);
    let owner = session(LinuxKfdDriver::new());
    let device = activate(&owner, &fixture.vm);
    let file = backing_file(65536);
    let id = os_file::dma_buf_file_info(&file).unwrap().physical_id;
    let value = [0xff, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0x80];
    drm::with_script(
        [ExportFabric { gem: 9, value }, ImportFabric { value, file }],
        || {
            let render = fixture.vm.render().unwrap();
            assert!(drm::export_fabric_handle(render, 0).is_err());
            let bytes = drm::export_fabric_handle(render, 9).unwrap();
            assert_eq!(bytes, value);
            let mut imported = api::import_fabric_virtual_memory(&device, bytes).unwrap();
            assert_eq!(imported.info().physical_backing_id, id);
            assert_eq!(
                api::fabric_virtual_memory_ready(&imported)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
            assert_eq!(
                api::export_fabric_virtual_memory(&imported)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
            let export = api::export_virtual_memory(&imported).unwrap();
            imported.free().unwrap();
            assert!(api::export_virtual_memory(&imported).is_err());
            assert!(api::export_fabric_virtual_memory(&imported).is_err());
            assert_eq!(
                os_file::dma_buf_file_info(&File::from(export.into_fd()))
                    .unwrap()
                    .physical_id,
                id
            );
        },
    );
}
