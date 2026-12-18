// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

use super::constants::{ELF_MACHINE_AMDGPU, ELF_OS_ABI_AMDGPU_HSA, ELF_TYPE_DYN};
use super::*;
use crate::test_support::*;

#[test]
/// Checks rejection of truncated and corrupt ELF tables.
fn rejects_truncated_and_corrupt_elf_tables() {
    let original = gfx1201_code_object();
    // The last section header ends at byte 384. Every shorter prefix is
    // missing either the ELF header or part of its declared section table.
    for length in 0..384 {
        assert!(matches!(
            parse_elf64(&original[..length]),
            Err(Error::InvalidObject)
        ));
    }

    let mut bytes = original.clone();
    write_u64(&mut bytes, 32, u64::MAX);
    write_u16(&mut bytes, 56, 1);
    assert!(matches!(parse_elf64(&bytes), Err(Error::InvalidObject)));

    let mut bytes = original.clone();
    write_u64(&mut bytes, 40, u64::MAX);
    assert!(matches!(parse_elf64(&bytes), Err(Error::InvalidObject)));

    let symbol_section = 64 + 128;
    let string_section = 64 + 64;
    let cases: &[(usize, u64)] = &[
        (symbol_section + 24, u64::MAX),
        (symbol_section + 32, u64::MAX),
        (symbol_section + 56, 0),
        (string_section + 24, u64::MAX),
        (string_section + 32, u64::MAX),
    ];
    for &(offset, value) in cases {
        let mut bytes = original.clone();
        write_u64(&mut bytes, offset, value);
        let layout = parse_elf64(&bytes).unwrap();
        assert!(matches!(
            amdgpu_symbols(&bytes, layout, &[SECTION_SYMTAB]),
            Err(Error::InvalidObject)
        ));
    }

    let mut bytes = original.clone();
    write_u32(&mut bytes, symbol_section + 40, 5);
    let layout = parse_elf64(&bytes).unwrap();
    assert!(matches!(
        amdgpu_symbols(&bytes, layout, &[SECTION_SYMTAB]),
        Err(Error::InvalidObject)
    ));

    let mut bytes = original.clone();
    bytes[385] = 0xff; // invalid UTF-8 in the first symbol name
    let layout = parse_elf64(&bytes).unwrap();
    assert!(matches!(
        amdgpu_symbols(&bytes, layout, &[SECTION_SYMTAB]),
        Err(Error::InvalidObject)
    ));

    let mut bytes = original;
    bytes[409] = b'x'; // remove the final NUL in the string table
    let layout = parse_elf64(&bytes).unwrap();
    assert!(matches!(
        amdgpu_symbols(&bytes, layout, &[SECTION_SYMTAB]),
        Err(Error::InvalidObject)
    ));
}

#[test]
/// Verifies that generated ELF mutations keep parser and relocator bounded.
fn generated_elf_mutations_keep_parser_and_relocator_bounded() {
    let original = gfx1201_code_object();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    // Deterministic malformed-input sweep, including table offsets,
    // counts, symbol strings and bytes that can become relocation headers.
    for case in 0..4096 {
        let mut bytes = original.clone();
        for _ in 0..=(case % 8) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let index = usize::try_from(seed % u64::try_from(bytes.len()).unwrap()).unwrap();
            bytes[index] ^= seed.to_le_bytes()[4] | 1;
        }
        let length = if case % 4 == 0 {
            usize::try_from(seed % u64::try_from(bytes.len() + 1).unwrap()).unwrap()
        } else {
            bytes.len()
        };
        let bytes = &bytes[..length];
        if let Ok(layout) = parse_elf64(bytes) {
            let _ = amdgpu_symbols(bytes, layout, &[SECTION_SYMTAB, SECTION_DYNSYM]);
            let mut image = [0_u8; 256];
            let _ = apply_amdgpu_relocations(bytes, layout, 0x100, 0x1000, &mut image, |_| None);
        }
    }
}

/// Byte extent of one ELF section-header entry.
const SECTION_ENTRY_SIZE: usize = 64;
/// Number of sections in the relocation fixture.
const SECTION_COUNT: usize = 4;
/// Byte offset of the symbol table in the fixture.
const SYMBOL_OFFSET: usize = SECTION_ENTRY_SIZE * SECTION_COUNT;
/// Byte offset of the relocation table in the fixture.
const RELOCATION_OFFSET: usize = SYMBOL_OFFSET + 48;
/// Byte offset of the string table in the fixture.
const STRING_OFFSET: usize = RELOCATION_OFFSET + 48;

fn relocation_fixture() -> (Vec<u8>, Layout) {
    let mut bytes = vec![0_u8; STRING_OFFSET + 1];

    let symbol_section = SECTION_ENTRY_SIZE;
    write_u32(&mut bytes, symbol_section + 4, SECTION_DYNSYM);
    write_u64(&mut bytes, symbol_section + 24, SYMBOL_OFFSET as u64);
    write_u64(&mut bytes, symbol_section + 32, 48);
    write_u32(&mut bytes, symbol_section + 40, 3);
    write_u64(&mut bytes, symbol_section + 56, 24);
    write_u16(&mut bytes, SYMBOL_OFFSET + 24 + 6, 1);
    write_u64(&mut bytes, SYMBOL_OFFSET + 24 + 8, 0x140);

    let string_section = SECTION_ENTRY_SIZE * 3;
    write_u32(&mut bytes, string_section + 4, SECTION_STRTAB);
    write_u64(&mut bytes, string_section + 24, STRING_OFFSET as u64);
    write_u64(&mut bytes, string_section + 32, 1);

    let relocation_section = SECTION_ENTRY_SIZE * 2;
    write_u32(&mut bytes, relocation_section + 4, SECTION_RELA);
    write_u64(
        &mut bytes,
        relocation_section + 24,
        RELOCATION_OFFSET as u64,
    );
    write_u64(&mut bytes, relocation_section + 32, 48);
    write_u32(&mut bytes, relocation_section + 40, 1);
    write_u64(&mut bytes, relocation_section + 56, 24);

    write_u64(&mut bytes, RELOCATION_OFFSET, 0x120);
    write_u64(
        &mut bytes,
        RELOCATION_OFFSET + 8,
        u64::from(RELOCATION_RELATIVE_64),
    );
    write_i64(&mut bytes, RELOCATION_OFFSET + 16, 0x180);
    write_u64(&mut bytes, RELOCATION_OFFSET + 24, 0x128);
    write_u64(
        &mut bytes,
        RELOCATION_OFFSET + 32,
        (1_u64 << 32) | u64::from(RELOCATION_ABSOLUTE_64),
    );
    write_i64(&mut bytes, RELOCATION_OFFSET + 40, 8);

    let layout = Layout {
        os_abi: ELF_OS_ABI_AMDGPU_HSA,
        abi_version: 0,
        kind: ELF_TYPE_DYN,
        machine: ELF_MACHINE_AMDGPU,
        flags: 0,
        program_offset: 0,
        program_entry_size: 0,
        program_count: 0,
        section_offset: 0,
        section_entry_size: SECTION_ENTRY_SIZE,
        section_count: SECTION_COUNT,
    };
    (bytes, layout)
}

#[test]
fn applies_relative_and_defined_absolute_relocations() {
    let (bytes, layout) = relocation_fixture();
    let mut image = [0_u8; 256];
    assert_eq!(
        apply_amdgpu_relocations(&bytes, layout, 0x100, 0x1000, &mut image, |_| None,),
        Ok(())
    );
    assert_eq!(read_u64(&image, 0x20), Some(0x1080));
    assert_eq!(read_u64(&image, 0x28), Some(0x1048));
    // A supplied destination may be below the object's preferred virtual base.
    assert_eq!(
        apply_amdgpu_relocations(&bytes, layout, 0x100, 0x80, &mut image, |_| None),
        Ok(())
    );
    assert_eq!(read_u64(&image, 0x20), Some(0x100));
    assert_eq!(read_u64(&image, 0x28), Some(0xc8));
}

#[test]
fn absolute_relocations_apply_signed_addends_before_selecting_a_word() {
    let (mut bytes, layout) = relocation_fixture();
    // SHN_ABS stays independent of load bias. Subtract across the low-word
    // boundary so applying the addend after selecting the word would fail.
    write_u16(&mut bytes, SYMBOL_OFFSET + 24 + 6, SYMBOL_ABSOLUTE);
    write_u64(&mut bytes, SYMBOL_OFFSET + 24 + 8, 0x1234_5679_0000_0000);
    write_i64(&mut bytes, RELOCATION_OFFSET + 40, -2);
    for (kind, expected) in [
        (RELOCATION_ABSOLUTE_32_LO, 0xffff_fffe),
        (RELOCATION_ABSOLUTE_32_HI, 0x1234_5678),
        (RELOCATION_ABSOLUTE_32, 0xffff_fffe),
    ] {
        write_u32(&mut bytes, RELOCATION_OFFSET + 32, kind);
        let mut image = [0xa5; 48];
        apply_amdgpu_relocations(&bytes, layout, 0x100, 0x9000, &mut image, |_| None).unwrap();
        assert_eq!(read_u32(&image, 40), Some(expected));
        assert_eq!(image[44..], [0xa5; 4]);
    }
}

#[test]
fn dynamic_relocations_require_valid_tables_and_complete_destinations() {
    let (original, layout) = relocation_fixture();
    let rela = 2 * SECTION_ENTRY_SIZE;
    let apply = |bytes: &[u8], image: &mut [u8]| {
        apply_amdgpu_relocations(bytes, layout, 0x100, 0x1000, image, |_| None)
    };
    let mut bytes = original.clone();
    write_u32(&mut bytes, rela + 44, 1); // Linker already applied this section.
    let mut image = [0xa5; 48];
    apply(&bytes, &mut image).unwrap();
    assert_eq!(image, [0xa5; 48]);
    for (offset, value) in [
        (rela + 44, 4),
        (rela + 40, 4),
        (rela + 40, 3), // STRTAB is not a symbol table.
        (rela + 56, 16),
        (rela + 32, 47),
        (RELOCATION_OFFSET + 32, u32::MAX),
        (RELOCATION_OFFSET + 36, 2),
        (RELOCATION_OFFSET + 24, 0xff),
        (RELOCATION_OFFSET + 24, 0x129),
    ] {
        let mut bytes = original.clone();
        write_u32(&mut bytes, offset, value);
        assert_eq!(apply(&bytes, &mut image), Err(Error::InvalidObject));
    }
    let mut bytes = original;
    write_u16(&mut bytes, SYMBOL_OFFSET + 24 + 6, 4);
    assert_eq!(apply(&bytes, &mut image), Err(Error::InvalidObject));
}

#[test]
fn load_plan_checks_file_extents_alignment_and_exact_output_length() {
    let original = loadable_gfx1201_code_object();
    let layout = parse_elf64(&original).unwrap();
    for alignment in [0, 3] {
        assert!(matches!(
            LoadPlan::new(&original, layout, alignment),
            Err(Error::InvalidObject)
        ));
    }
    let plan = LoadPlan::new(&original, layout, 256).unwrap();
    for size in [0x10ff, 0x1101] {
        let mut image = vec![0xa5; size];
        assert_eq!(
            plan.write_amdgpu_image(0x4000, &mut image, |_| None),
            Err(Error::InvalidObject)
        );
        assert!(image.iter().all(|byte| *byte == 0xa5));
    }
    for (offset, value) in [(32, 65), (8, original.len() as u64)] {
        let mut bytes = original.clone();
        let header = bytes.len() - 112;
        write_u64(&mut bytes, header + offset, value);
        assert!(matches!(
            crate::CodeObject::parse(&bytes).unwrap().load_size(),
            Err(crate::Error::InvalidObject)
        ));
    }
    let mut bytes = original;
    let header = bytes.len() - 112;
    write_u16(&mut bytes, 56, 1);
    write_u64(&mut bytes, header + 32, 0);
    write_u64(&mut bytes, header + 40, 0);
    assert!(matches!(
        crate::CodeObject::parse(&bytes).unwrap().load_size(),
        Err(crate::Error::InvalidObject)
    ));
}
