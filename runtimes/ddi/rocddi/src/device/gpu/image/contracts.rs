// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Host checks for image formats, address fields, pitches and imported views.

#![allow(clippy::unwrap_used)]

use super::*;

const GENERATIONS: [Generation; 5] = [
    Generation::Gfx9,
    Generation::Gfx10,
    Generation::Gfx103,
    Generation::Gfx11,
    Generation::Gfx12,
];

const TEXTURE: Description = Description {
    geometry: Geometry::Texture2D,
    width: 37,
    height: 9,
    slices: 1,
};

#[test]
fn native_mip_base_must_satisfy_both_layout_and_register_alignment() {
    let format = format(ChannelOrder::Rgba, ChannelType::Unorm8).unwrap();
    for generation in GENERATIONS {
        for (alignment, data) in [(0, 0x10000), (3, 0x30000), (64, 0x10040), (65536, 0x10100)] {
            let chain = MipChainLayout {
                alignment,
                swizzle_mode: 2,
                levels: 3,
            };
            assert!(
                native_mip_descriptor_for(generation, TEXTURE, format, chain, 64, data).is_err(),
                "{generation:?} accepted alignment {alignment} at {data:#x}"
            );
        }
    }
}

const DATA: u64 = 0xab12_3456_7800;

fn texture_address(words: &[u32; 12]) -> u64 {
    (u64::from(words[1] & 0xff) << 40) | (u64::from(words[0]) << 8)
}

fn resource_size(generation: Generation, words: &[u32; 12]) -> (usize, usize) {
    let (width, height) = match generation {
        Generation::Gfx9 => (words[2] & 0x3fff, (words[2] >> 14) & 0x3fff),
        Generation::Gfx12 => (
            ((words[2] & 0x3fff) << 2) | (words[1] >> 30),
            (words[2] >> 14) & 0xffff,
        ),
        _ => (
            ((words[2] & 0xfff) << 2) | (words[1] >> 30),
            (words[2] >> 14) & 0x3fff,
        ),
    };
    (width as usize + 1, height as usize + 1)
}

fn check_format(
    generation: Generation,
    format: Format,
    selectors: [u32; 4],
    texture_only: bool,
) -> u32 {
    let buffer = Description {
        geometry: Geometry::Buffer,
        height: 1,
        ..TEXTURE
    };
    let linear = layout(TEXTURE, format, 0, 0).unwrap();
    let packed = layout(buffer, format, usize::MAX, usize::MAX).unwrap();
    let texture = descriptor_for(generation, TEXTURE, format, linear, DATA).unwrap();
    assert_eq!(texture_address(&texture), DATA);
    assert_eq!(
        resource_size(generation, &texture),
        (TEXTURE.width, TEXTURE.height)
    );
    assert_eq!(
        selectors,
        std::array::from_fn(|i| (texture[3] >> (3 * i)) & 7)
    );

    let result = descriptor_for(generation, buffer, format, packed, DATA);
    if generation == Generation::Gfx9 && texture_only {
        assert_eq!(result, Err(ImageError::Format));
        return texture[1] >> 20;
    }
    let bytes = result.unwrap();
    let texture_code = match generation {
        Generation::Gfx9 => {
            assert_eq!((texture[1] >> 20) & 63, (bytes[3] >> 15) & 15);
            assert_eq!((texture[1] >> 26) & 15, (bytes[3] >> 12) & 7);
            texture[1] >> 20
        }
        Generation::Gfx10 | Generation::Gfx103 => (texture[1] >> 20) & 511,
        Generation::Gfx11 => (texture[1] >> 20) & 255,
        Generation::Gfx12 => (texture[1] >> 17) & 255,
    };
    if generation != Generation::Gfx9 {
        assert_eq!(texture_code, (bytes[3] >> 12) & 511);
    }
    assert_eq!(
        u64::from(bytes[0]) | (u64::from(bytes[1] & 0xffff) << 32),
        DATA
    );
    assert_eq!((bytes[1] >> 16) as usize, format.bytes);
    assert_eq!(bytes[2] as usize, TEXTURE.width * format.bytes);
    assert_eq!(
        selectors,
        std::array::from_fn(|i| (bytes[3] >> (3 * i)) & 7)
    );
    assert_eq!(bytes[10] as usize, TEXTURE.width);
    assert_eq!(bytes[11], 1);
    texture_code
}

#[test]
fn every_advertised_format_has_matching_buffer_and_texture_encodings() {
    use ChannelOrder::{A, Argb, Bgra, Depth, Intensity, Luminance, R, Ra, Rg, Rgb, Rgba, Srgba};
    use ChannelType::{
        Float16, Float32, Sint8, Sint16, Sint32, Snorm8, Snorm16, Uint8, Uint16, Uint32, Unorm8,
        Unorm16, Unorm555, Unorm565, Unorm101010,
    };
    let orders = [
        (A, 1, [0, 0, 0, 4]),
        (R, 1, [4, 0, 0, 1]),
        (Rg, 2, [4, 5, 0, 1]),
        (Ra, 2, [4, 0, 0, 5]),
        (Rgb, 3, [6, 5, 4, 1]),
        (Rgba, 4, [4, 5, 6, 7]),
        (Bgra, 4, [6, 5, 4, 7]),
        (Argb, 4, [5, 6, 7, 4]),
        (Srgba, 4, [4, 5, 6, 7]),
        (Intensity, 1, [4; 4]),
        (Luminance, 1, [4, 4, 4, 1]),
        (Depth, 1, [4, 0, 0, 0]),
    ];
    for (order, channels, selectors) in orders {
        let mut used = GENERATIONS.map(|_| std::collections::BTreeSet::new());
        for ty in [
            Float16,
            Float32,
            Sint8,
            Sint16,
            Sint32,
            Snorm8,
            Snorm16,
            Uint8,
            Uint16,
            Uint32,
            Unorm8,
            Unorm16,
            Unorm555,
            Unorm565,
            Unorm101010,
        ] {
            let scalar = match ty {
                Snorm8 | Unorm8 | Sint8 | Uint8 => 1,
                Snorm16 | Unorm16 | Sint16 | Uint16 | Float16 => 2,
                Sint32 | Uint32 | Float32 => 4,
                _ => 0,
            };
            let expected = match (order, ty) {
                (Rgb, Unorm555 | Unorm565) => 2,
                (Rgb | Rgba, Unorm101010) | (Srgba, Unorm8) => 4,
                (Depth, Unorm16 | Float32)
                | (
                    Intensity | Luminance,
                    Snorm8 | Unorm8 | Snorm16 | Unorm16 | Float16 | Float32,
                ) => scalar,
                (Bgra | Argb, _) if scalar == 1 => 4,
                (R | A | Rg | Ra | Rgba, _) => channels * scalar,
                _ => 0,
            };
            let result = format(order, ty);
            assert_eq!(
                result.map_or(0, |value| value.bytes),
                expected,
                "{order:?} {ty:?}"
            );
            if let Some(format) = result {
                let texture_only = order == Srgba || matches!(ty, Unorm555 | Unorm565);
                for (generation, codes) in GENERATIONS.into_iter().zip(&mut used) {
                    assert!(
                        codes.insert(check_format(generation, format, selectors, texture_only)),
                        "aliased {generation:?} encoding for {order:?} {ty:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn native_import_and_each_mip_view_preserve_storage_geometry() {
    let color = format(ChannelOrder::Rgba, ChannelType::Unorm8).unwrap();
    let raw = format(ChannelOrder::R, ChannelType::Uint32).unwrap();
    for generation in GENERATIONS {
        for (geometry, height, slices, kind) in [
            (Geometry::Texture1D, 1, 1, 8),
            (Geometry::Texture2D, 33, 1, 9),
            (Geometry::Texture3D, 33, 17, 10),
            (Geometry::Texture1DArray, 1, 17, 12),
            (Geometry::Texture2DArray, 33, 17, 13),
        ] {
            let desc = Description {
                geometry,
                width: 129,
                height,
                slices,
            };
            let surface = layout(desc, color, 0, 0).unwrap();
            let chain = MipChainLayout {
                alignment: 65536,
                swizzle_mode: 4,
                levels: 8,
            };
            let native =
                native_mip_descriptor_for(generation, desc, color, chain, 192, 0x10000).unwrap();
            assert_eq!(native[3] >> 28, kind);
            let mut source: [u32; 8] = native[..8].try_into().unwrap();
            source[6] = 0x0055_aa55;
            if generation == Generation::Gfx12 {
                source[7] = 0x1234_5678;
            }
            let imported =
                imported_descriptor_for(generation, desc, color, surface, DATA, source).unwrap();
            assert_eq!(texture_address(&imported), DATA);
            assert_eq!(resource_size(generation, &imported), (desc.width, height));
            assert_eq!(imported[6] & 0x00ff_ffff, 0x0055_aa55);
            if generation == Generation::Gfx12 {
                assert_eq!(imported[7], source[7]);
            }
            for levels in 0..=9 {
                let view = imported_mip_chain_for(generation, imported, desc, source, levels);
                if !(2..=8).contains(&levels) {
                    assert_eq!(view, Err(ImageError::Size));
                    continue;
                }
                let view = view.unwrap();
                assert_eq!(view[11] as usize, levels);
                for level in 0..view[11] {
                    let words = mip_level_view_for(generation, view, level, raw).unwrap();
                    assert_eq!(base_mip_level(generation, &words), level);
                    let last = if generation == Generation::Gfx12 {
                        (words[3] >> 15) & 31
                    } else {
                        (words[3] >> 16) & 15
                    };
                    assert_eq!(last, level);
                    assert_eq!(texture_address(&words), DATA);
                    assert_eq!(resource_size(generation, &words), (desc.width, height));
                    assert_eq!(words[3] >> 20, imported[3] >> 20);
                    assert_eq!(&words[4..11], &imported[4..11]);
                }
            }
            let limit = if generation == Generation::Gfx12 {
                32
            } else {
                16
            };
            assert_eq!(
                mip_level_view_for(generation, imported, limit, raw),
                Err(ImageError::Size)
            );
        }
    }
}

#[test]
fn gfx12_import_checks_exact_mip_extents_and_preserves_metadata_on_crop() {
    let format = format(ChannelOrder::Rg, ChannelType::Float16).unwrap();
    let desc = Description {
        geometry: Geometry::Texture2DArray,
        slices: 3,
        ..TEXTURE
    };
    let chain = MipChainLayout {
        alignment: 4096,
        swizzle_mode: 5,
        levels: 4,
    };
    let native = native_mip_descriptor(desc, format, chain, 0x10000).unwrap();
    let mut source: [u32; 8] = native[..8].try_into().unwrap();
    source[2] |= 0xc000_0000;
    source[6] = 0x0123_4567;
    source[7] = 0x89ab_cdef;
    for requested in [
        Description { width: 16, ..desc },
        Description { height: 5, ..desc },
        Description { slices: 2, ..desc },
    ] {
        let surface = layout(requested, format, 0, 0).unwrap();
        let imported = imported_descriptor(requested, format, surface, DATA, source).unwrap();
        assert_eq!(
            resource_size(Generation::Gfx12, &imported),
            (requested.width, requested.height)
        );
        assert_eq!(imported[2] >> 30, 3);
        assert_eq!(&imported[4..8], &source[4..8]);
        assert_eq!(
            imported_mip_chain(imported, requested, source, 2),
            Err(ImageError::Size)
        );
    }
    let view = mip_level_view(native, 1, format);
    assert_eq!(
        imported_mip_chain(view, desc, source, 2),
        Err(ImageError::Size)
    );
    let restricted = imported_mip_chain(native, desc, source, 2).unwrap();
    assert_eq!(
        imported_mip_chain(restricted, desc, source, 3),
        Err(ImageError::Size)
    );
}

#[test]
fn generation_and_linear_pitch_boundaries_follow_the_register_interface() {
    for (gfx_major, gfx_minor, expected) in [
        (9, 4, Some(Generation::Gfx9)),
        (10, 1, Some(Generation::Gfx10)),
        (10, 2, None),
        (10, 3, Some(Generation::Gfx103)),
        (11, 0, Some(Generation::Gfx11)),
        (12, 0, Some(Generation::Gfx12)),
    ] {
        let info = GpuInfo {
            gfx_major,
            gfx_minor,
            ..GpuInfo::default()
        };
        assert_eq!(Generation::from_gpu(&info), expected);
    }
    let format = format(ChannelOrder::R, ChannelType::Unorm8).unwrap();
    for row in [255, 257] {
        assert!(matches!(
            layout(TEXTURE, format, row, 0),
            Err(ImageError::Pitch)
        ));
    }
    let array = Description {
        geometry: Geometry::Texture2DArray,
        slices: 2,
        ..TEXTURE
    };
    let slice = TEXTURE.height * 256;
    assert_eq!(layout(array, format, 256, slice).unwrap().size, 2 * slice);
    assert!(matches!(
        layout(array, format, 256, slice + 256),
        Err(ImageError::Pitch)
    ));
    assert!(matches!(
        layout(array, format, 512, 0),
        Err(ImageError::Pitch)
    ));
    assert!(matches!(
        layout(TEXTURE, format, usize::MAX & !255, 0),
        Err(ImageError::Size)
    ));

    for generation in GENERATIONS {
        // GFX10.1 infers the pitch. GFX10.3/11 encode 14 bits, and
        // GFX9/12 encode 16 bits. Each field holds the element pitch minus one.
        let maximum = match generation {
            Generation::Gfx10 => 256,
            Generation::Gfx103 | Generation::Gfx11 => 16384,
            Generation::Gfx9 | Generation::Gfx12 => 65536,
        };
        let encode = |pitch| {
            descriptor_for(
                generation,
                TEXTURE,
                format,
                layout(TEXTURE, format, pitch, 0).unwrap(),
                DATA,
            )
        };
        assert!(encode(maximum).is_ok());
        assert!(encode(maximum + 256).is_err());
    }
}

#[test]
fn imports_validate_addresses_types_and_legacy_element_widths() {
    let buffer = Description {
        geometry: Geometry::Buffer,
        height: 1,
        ..TEXTURE
    };
    let formats = [
        (ChannelOrder::R, ChannelType::Uint8),
        (ChannelOrder::R, ChannelType::Uint16),
        (ChannelOrder::R, ChannelType::Uint32),
        (ChannelOrder::Rg, ChannelType::Uint32),
        (ChannelOrder::Rgba, ChannelType::Uint32),
    ]
    .map(|(order, ty)| format(order, ty).unwrap());
    for generation in GENERATIONS {
        let format = formats[0];
        let linear = layout(TEXTURE, format, 0, 0).unwrap();
        assert_eq!(
            imported_descriptor_for(generation, TEXTURE, format, linear, DATA + 1, [0; 8]),
            Err(ImageError::Pitch)
        );
        assert_eq!(
            imported_descriptor_for(generation, TEXTURE, format, linear, DATA, [0; 8]),
            Err(ImageError::Format)
        );
        let packed = layout(buffer, format, 0, 0).unwrap();
        assert_eq!(
            imported_descriptor_for(generation, buffer, format, packed, DATA, [0; 8]),
            descriptor_for(generation, buffer, format, packed, DATA)
        );
        let chain = MipChainLayout {
            alignment: 256,
            swizzle_mode: 1,
            levels: 2,
        };
        assert!(native_mip_descriptor_for(generation, buffer, format, chain, 64, DATA).is_err());
    }
    for source_format in formats {
        let generation = Generation::Gfx9;
        let surface = layout(TEXTURE, source_format, 0, 0).unwrap();
        let words = descriptor_for(generation, TEXTURE, source_format, surface, DATA).unwrap();
        let mut source: [u32; 8] = words[..8].try_into().unwrap();
        for view in formats {
            let result = imported_descriptor_for(generation, TEXTURE, view, surface, DATA, source);
            assert_eq!(result.is_ok(), source_format.bytes == view.bytes);
        }
        source[1] &= !(63 << 20);
        assert_eq!(
            imported_descriptor_for(generation, TEXTURE, source_format, surface, DATA, source),
            Err(ImageError::Format)
        );
    }
}
