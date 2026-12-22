// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Compare native image transfers with the device instructions used for imports.

use super::*;
use crate::api::image::*;
use crate::api::memory::allocation::{hsa_amd_memory_pool_allocate, hsa_amd_memory_pool_free};
use crate::api::memory::pointer::hsa_amd_agents_allow_access;
use std::ptr::{null, null_mut};

static GPU: HsaAgent = HsaAgent {
    handle: GPU_AGENT_BASE,
};
const RW: u32 = ACCESS_PERMISSION_RW;
const UINT32: HsaExtImageFormat = HsaExtImageFormat {
    channel_type: 13,
    channel_order: 1,
};

/// Reserve the entire surface, including alignment padding, until all views retire.
fn storage(info: HsaExtImageDataInfo) -> (*mut c_void, *mut c_void) {
    let pool = crate::agent::Agents::cpu_pool(0, crate::memory::CpuPoolKind::Fine);
    let mut base = null_mut();
    assert!(info.size != 0 && info.alignment.is_power_of_two());
    // SAFETY: The pool owns the aligned subrange through the last synchronous transfer.
    unsafe {
        assert_eq!(
            hsa_amd_memory_pool_allocate(pool, info.size + info.alignment, 0, &raw mut base),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_agents_allow_access(1, &raw const GPU, null(), base),
            SUCCESS
        );
        let offset = base.align_offset(info.alignment);
        assert!(offset < info.alignment);
        let data = base.byte_add(offset);
        data.write_bytes(0, info.size);
        (base, data)
    }
}

/// A version-one AMD layout includes eight inline resource descriptor words.
/// Read the actual published descriptor through its retained host mapping.
fn exported_layout(image: HsaExtImage) -> [u32; 10] {
    let (snapshot, _lease) = image_snapshot(GPU, image).unwrap();
    assert_eq!(hsa_ext_image_destroy(GPU, image), RESOURCE_BUSY);
    let pci = lock().unwrap().as_ref().unwrap().agents.gpus[0]
        .endpoint
        .pci
        .unwrap();
    let mut layout = [0; 10];
    layout[0] = 1;
    layout[1] = (pci.vendor_id << 16) | pci.device_id;
    let host = snapshot.record.allocation.info().host_address.unwrap();
    // SAFETY: The snapshot owns the mapping, including the eight published words.
    unsafe { layout[2..].copy_from_slice(std::slice::from_raw_parts(host as *const u32, 8)) };
    layout
}

fn level(parent: HsaExtImage, index: u32) -> HsaExtImage {
    let mut view = HsaExtImage { handle: 0 };
    // SAFETY: Both handles are live. A null descriptor inherits the parent format.
    assert_eq!(
        unsafe {
            hsa_ext_image_mipmap_array_get_level(
                GPU,
                &raw const parent,
                index,
                null(),
                &raw mut view,
            )
        },
        SUCCESS
    );
    view
}

/// All fixtures have four-byte pixels. Exercise both directions independently
/// so identical mistakes in import and export cannot cancel each other out.
fn compare(native: HsaExtImage, imported: HsaExtImage, extent: HsaDim3) {
    let origin = HsaDim3 { x: 0, y: 0, z: 0 };
    let whole = HsaExtImageRegion {
        offset: origin,
        range: extent,
    };
    let last = HsaExtImageRegion {
        offset: HsaDim3 {
            x: extent.x - 1,
            y: extent.y - 1,
            z: extent.z - 1,
        },
        range: HsaDim3 { x: 1, y: 1, z: 1 },
    };
    let count = extent.x * extent.y * extent.z;
    let mut expected: Vec<_> = (0..count).map(|i| i.wrapping_mul(0x0102_0305)).collect();
    let mut actual = vec![0_u32; count as usize];
    let zero = [0_u32; 4];
    let region = &raw const whole;
    let output = actual.as_mut_ptr().cast();
    // SAFETY: Both handles describe the same live storage. The vectors span
    // the complete tightly packed region. All calls complete synchronously.
    unsafe {
        let input = expected.as_ptr().cast();
        assert_eq!(
            hsa_ext_image_import(GPU, input, 0, 0, native, region),
            SUCCESS
        );
        assert_eq!(
            hsa_ext_image_export(GPU, imported, output, 0, 0, region),
            SUCCESS
        );
        check_words("hardware read", &actual, &expected);

        for word in &mut expected {
            *word = !*word;
        }
        let input = expected.as_ptr().cast();
        assert_eq!(
            hsa_ext_image_import(GPU, input, 0, 0, imported, region),
            SUCCESS
        );
        assert_eq!(
            hsa_ext_image_clear(GPU, imported, zero.as_ptr().cast(), &raw const last),
            SUCCESS
        );
        *expected.last_mut().unwrap() = 0;
        assert_eq!(
            hsa_ext_image_export(GPU, native, output, 0, 0, region),
            SUCCESS
        );
        check_words("native read", &actual, &expected);

        assert_eq!(
            hsa_ext_image_clear(GPU, native, zero.as_ptr().cast(), region),
            SUCCESS
        );
        assert_eq!(
            hsa_ext_image_export(GPU, imported, output, 0, 0, region),
            SUCCESS
        );
        assert!(actual.iter().all(|&word| word == 0));
    }
}

/// Report the first mismatch without dumping a whole image on failure.
fn check_words(operation: &str, actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a, b, "{operation} at texel {index}");
    }
}

#[test]
#[ignore = "requires GFX1201 and KFD; run in isolation"]
fn imported_layouts_match_native_rows_and_mip_views() {
    assert_eq!(crate::hsa_init(), SUCCESS);
    // The first 2D level spans the one MiB transfer chunk boundary. Arrays
    // retain their layer count down the chain, while a volume shrinks in z.
    let format = |channel_type, channel_order| HsaExtImageFormat {
        channel_type,
        channel_order,
    };
    let cases = [
        (0, 33, 0, 0, 0, 1, UINT32),
        (1, 1025, 257, 0, 0, 3, UINT32),
        (2, 35, 13, 5, 0, 3, format(12, 3)), // RG16
        (3, 31, 0, 0, 3, 3, UINT32),
        (4, 30, 3, 0, 2, 1, format(7, 8)),  // packed RGBA
        (4, 37, 17, 0, 3, 3, format(2, 8)), // RGBA8
    ];
    for (geometry, width, height, depth, array_size, mipmap_levels, format) in cases {
        let desc = HsaExtImageDescriptorV2 {
            geometry,
            width,
            height,
            depth,
            array_size,
            format,
            mipmap_levels,
        };
        let mut info = HsaExtImageDataInfo::default();
        let mut native = HsaExtImage { handle: 0 };
        let mut imported = HsaExtImage { handle: 0 };
        // SAFETY: Outputs are live locals, the full layout is available on
        // each import, and the surface remains allocated until all views retire.
        unsafe {
            assert_eq!(
                hsa_ext_image_data_get_info_v2(GPU, &raw const desc, RW, &raw mut info),
                SUCCESS
            );
            let (base, data) = storage(info);
            assert_eq!(
                hsa_ext_image_create_v2(GPU, &raw const desc, data, RW, &raw mut native),
                SUCCESS
            );
            // Export an identical layout at a *different* address. Imported
            // reads and writes must rebase it onto the native image above.
            let (other_base, other) = storage(info);
            let mut template = HsaExtImage { handle: 0 };
            let request = &raw const desc;
            assert_eq!(
                hsa_amd_image_create_v2(GPU, request, null(), other, RW, &raw mut template),
                SUCCESS
            );
            let mut layout = exported_layout(template);
            assert_eq!(hsa_ext_image_destroy_v2(GPU, template), SUCCESS);

            layout[1] ^= 1;
            let out = &raw mut imported;
            assert_eq!(
                hsa_amd_image_create_v2(GPU, request, layout.as_ptr().cast(), data, RW, out),
                IMAGE_FORMAT_UNSUPPORTED
            );
            assert_eq!(imported.handle, 0);
            layout[1] ^= 1;
            let layout = layout.as_ptr().cast();
            // The AMD interop API treats a misaligned imported allocation
            // separately from an unsupported vendor descriptor.
            assert_eq!(
                hsa_amd_image_create_v2(GPU, request, layout, data.byte_add(1), RW, out),
                INVALID_ALLOCATION
            );
            assert_eq!(imported.handle, 0);
            if mipmap_levels == 1 {
                let simple = desc.into();
                assert_eq!(
                    hsa_amd_image_create(GPU, &raw const simple, layout, data, RW, out),
                    SUCCESS
                );
            } else {
                assert_eq!(
                    hsa_amd_image_create_v2(GPU, request, layout, data, RW, out),
                    SUCCESS
                );
            }
            let pairs: Vec<_> = if mipmap_levels == 1 {
                vec![(native, imported)]
            } else {
                let views = (0..u32::try_from(mipmap_levels).unwrap())
                    .map(|i| (level(native, i), level(imported, i)))
                    .collect();
                assert_eq!(hsa_ext_image_destroy_v2(GPU, native), SUCCESS);
                assert_eq!(hsa_ext_image_destroy_v2(GPU, imported), SUCCESS);
                views
            };
            for (index, (native, imported)) in pairs.into_iter().enumerate() {
                let shrink = |n: usize| u32::try_from((n >> index).max(1)).unwrap();
                let extent = HsaDim3 {
                    x: shrink(width),
                    y: if geometry == 3 {
                        u32::try_from(array_size).unwrap()
                    } else {
                        shrink(height)
                    },
                    z: if geometry == 4 {
                        u32::try_from(array_size).unwrap()
                    } else {
                        shrink(depth)
                    },
                };
                compare(native, imported, extent);
                assert_eq!(hsa_ext_image_destroy(GPU, native), SUCCESS);
                assert_eq!(hsa_ext_image_destroy(GPU, imported), SUCCESS);
            }
            assert_eq!(hsa_amd_memory_pool_free(other_base), SUCCESS);
            assert_eq!(hsa_amd_memory_pool_free(base), SUCCESS);
        }
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}
