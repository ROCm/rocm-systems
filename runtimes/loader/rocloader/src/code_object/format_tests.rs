// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

use super::*;
use crate::elf::{apply_amdgpu_relocations, constants::*};
use crate::test_support::*;

#[test]
/// Checks parsing of GFX1201 code object metadata and symbols.
fn parses_gfx1201_code_object_metadata_and_symbols() {
    let bytes = gfx1201_code_object();
    let object = CodeObject::parse(&bytes).unwrap();
    assert_eq!(object.version().ok(), Some(6));
    assert_eq!(object.target().ok(), Some(("gfx1201", 0)));
    let symbols = object.symbols(SymbolTableOrder::RegularFirst);
    assert!(symbols.is_ok());
    let Some(symbols) = symbols.ok() else {
        return;
    };
    assert_eq!(symbols.len(), 2);

    let kernel = &symbols[0];
    assert_eq!(kernel.full_name, "module::kernel.kd");
    assert_eq!(kernel.module_name, "module");
    assert_eq!(kernel.name, "kernel.kd");
    assert_eq!(kernel.kind, SymbolKind::Kernel);
    assert_eq!(kernel.linkage, SymbolLinkage::Program);
    assert!(kernel.is_definition);
    assert_eq!(kernel.kernarg_size, 16);
    assert_eq!(kernel.group_size, 32);
    assert_eq!(kernel.private_size, 4);
    assert!(kernel.dynamic_callstack);
    assert_eq!(kernel.wavefront_size, 32);

    let variable = &symbols[1];
    assert_eq!(variable.name, "global");
    assert_eq!(variable.kind, SymbolKind::Variable);
    assert_eq!(variable.allocation, VariableAllocation::Agent);
    assert_eq!(variable.segment, VariableSegment::Global);
    assert_eq!(variable.alignment, 8);
    assert!(!variable.is_const);
}

#[test]
fn only_defined_variables_in_nonwritable_sections_are_constant() {
    // Modern ELF .data has SHF_ALLOC | SHF_WRITE and .rodata has SHF_ALLOC.
    // Segment selection is independent of the section write permission.
    const ALLOC: u64 = 2;
    for (section, flags, segment, is_const) in [
        (
            4,
            ALLOC | SECTION_FLAG_WRITE,
            VariableSegment::Global,
            false,
        ),
        (4, ALLOC, VariableSegment::Global, true),
        (
            4,
            ALLOC | SECTION_FLAG_AMDGPU_HSA_READONLY,
            VariableSegment::Readonly,
            true,
        ),
        (SYMBOL_UNDEFINED, 0, VariableSegment::Global, false),
        (SYMBOL_COMMON, 0, VariableSegment::Global, false),
        (SYMBOL_ABSOLUTE, 0, VariableSegment::Global, false),
    ] {
        let mut bytes = gfx1201_code_object();
        write_u64(&mut bytes, 64 + 4 * 64 + 8, flags);
        write_u16(&mut bytes, 448 + 2 * 24 + 6, section);
        let symbols = CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::RegularFirst)
            .unwrap();
        assert_eq!(symbols[1].segment, segment);
        assert_eq!(symbols[1].is_const, is_const);
    }
}

#[test]
/// Checks rejection of non HSA ELF images.
fn rejects_non_hsa_elf_images() {
    let mut bytes = gfx1201_code_object();
    bytes[7] = 0;
    assert!(matches!(
        CodeObject::parse(&bytes),
        Err(Error::InvalidObject)
    ));
}

#[test]
/// Legacy kernels and short descriptor sections cannot use modern metadata.
fn rejects_legacy_and_truncated_kernel_descriptors() {
    let mut bytes = gfx1201_code_object();
    bytes[8] = 0;
    assert!(matches!(
        CodeObject::parse(&bytes),
        Err(Error::InvalidObject)
    ));
    let mut bytes = gfx1201_code_object();
    // The fixture has more bytes after .text, but those are not descriptor bytes.
    write_u64(&mut bytes, 64 + 192 + 32, 32);
    assert!(
        CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::RegularFirst)
            .is_err()
    );
    let mut bytes = gfx1201_code_object();
    bytes[448 + 24 + 4] = (SYMBOL_BINDING_GLOBAL << 4) | SYMBOL_TYPE_AMDGPU_HSA_KERNEL;
    assert!(
        CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::RegularFirst)
            .is_err()
    );
}

#[test]
/// External kernel descriptors resolve without local definition bytes.
fn resolves_undefined_kernel_descriptor_references() {
    for symbol_type in [0, SYMBOL_TYPE_OBJECT] {
        let mut bytes = gfx1201_code_object();
        let kernel = 448 + 24;
        bytes[kernel + 4] = (SYMBOL_BINDING_GLOBAL << 4) | symbol_type;
        write_u16(&mut bytes, kernel + 6, 0); // SHN_UNDEF
        write_u64(&mut bytes, kernel + 8, 0);
        write_u64(&mut bytes, kernel + 16, 0);

        // Append a relocation and relocate the header table to add its section.
        let mut sections = bytes[64..384].to_vec();
        let relocation = bytes.len();
        bytes.resize(relocation + 24, 0);
        write_u64(&mut bytes, relocation, 0x2000);
        write_u64(
            &mut bytes,
            relocation + 8,
            (1_u64 << 32) | u64::from(RELOCATION_ABSOLUTE_64),
        );
        let header = sections.len();
        sections.resize(header + 64, 0);
        write_u32(&mut sections, header + 4, SECTION_RELA);
        write_u64(&mut sections, header + 24, relocation as u64);
        write_u64(&mut sections, header + 32, 24);
        write_u32(&mut sections, header + 40, 2); // Symbol-table section.
        write_u64(&mut sections, header + 56, 24);
        let section_offset = bytes.len();
        bytes.extend_from_slice(&sections);
        write_u64(&mut bytes, 40, section_offset as u64);
        write_u16(&mut bytes, 60, 6);

        let object = CodeObject::parse(&bytes).unwrap();
        let symbols = object.symbols(SymbolTableOrder::DynamicFirst).unwrap();
        let imported = &symbols[0];
        assert_eq!(imported.full_name, "module::kernel.kd");
        assert_eq!(imported.kind, SymbolKind::Kernel);
        assert!(!imported.is_definition);
        assert_eq!((imported.group_size, imported.private_size), (0, 0));

        let mut image = [0_u8; 8];
        let missing =
            apply_amdgpu_relocations(&bytes, object.layout(), 0x2000, 0x4000, &mut image, |_| {
                None
            })
            .unwrap_err();
        assert_eq!(missing, crate::elf::Error::UndefinedSymbol);
        assert!(matches!(Error::from(missing), Error::UndefinedSymbol));
        let address = 0x1234_5678_0000;
        assert_eq!(
            apply_amdgpu_relocations(
                &bytes,
                object.layout(),
                0x2000,
                0x4000,
                &mut image,
                |name| { (name == imported.full_name).then_some(address) }
            ),
            Ok(())
        );
        assert_eq!(u64::from_le_bytes(image), address);
    }
}

#[test]
fn public_kernarg_size_is_padded_without_changing_the_descriptor_payload() {
    for (payload, expected) in [
        (0, 0),
        (1, 16),
        (16, 16),
        (28, 32),
        (92, 96),
        (u32::MAX - 15, u32::MAX - 15),
    ] {
        let mut bytes = gfx1201_code_object();
        write_u32(&mut bytes, 544 + 8, payload);
        let symbols = CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::DynamicFirst)
            .unwrap();
        assert_eq!(symbols[0].kernarg_size, payload);
        assert_eq!(symbols[0].kernarg_segment_size, expected);
        assert_eq!(symbols[0].kernarg_alignment, 16);
    }
    let mut bytes = gfx1201_code_object();
    write_u32(&mut bytes, 544 + 8, u32::MAX - 14);
    assert!(matches!(
        CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::RegularFirst),
        Err(Error::InvalidObject)
    ));
}

/// An unrelated note precedes the AMDGPU record. For eight-byte records
/// the descriptor padding depends on the header and name together.
fn with_metadata(descriptor: &[u8], as_section: bool, alignment: usize) -> Vec<u8> {
    let mut bytes = gfx1201_code_object();
    let offset = bytes.len();
    bytes.extend_from_slice(b"\x05\0\0\0\x08\0\0\0\x7b\0\0\0ACME\0");
    bytes.resize(bytes.len().next_multiple_of(alignment), 0);
    bytes.extend_from_slice(b"12345678");
    bytes.extend_from_slice(&7_u32.to_le_bytes());
    bytes.extend_from_slice(&u32::try_from(descriptor.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(&32_u32.to_le_bytes());
    bytes.extend_from_slice(b"AMDGPU\0");
    bytes.resize(bytes.len().next_multiple_of(alignment), 0);
    bytes.extend_from_slice(descriptor);
    bytes.resize(bytes.len().next_multiple_of(alignment), 0);
    let size = bytes.len() - offset;
    if as_section {
        let sections = bytes.len();
        bytes.extend_from_within(64..384);
        let note = bytes.len();
        bytes.resize(note + 64, 0);
        write_u64(&mut bytes, 40, sections as u64);
        write_u16(&mut bytes, 60, 6);
        write_u32(&mut bytes, note + 4, SECTION_NOTE);
        write_u64(&mut bytes, note + 24, offset as u64);
        write_u64(&mut bytes, note + 32, size as u64);
        write_u64(&mut bytes, note + 48, alignment as u64);
    } else {
        let note = bytes.len();
        bytes.resize(note + 56, 0);
        write_u64(&mut bytes, 32, note as u64);
        write_u16(&mut bytes, 56, 1);
        write_u32(&mut bytes, note, PROGRAM_NOTE);
        write_u64(&mut bytes, note + 8, offset as u64);
        write_u64(&mut bytes, note + 32, size as u64);
        write_u64(&mut bytes, note + 48, alignment as u64);
    }
    bytes
}

// A map keyed by amdhsa.kernels. Two records deliberately share a short
// name. The second has a nested extension before the full descriptor name.
const METADATA: &[u8] = b"\x81\xaeamdhsa.kernels\x92\
    \x83\xa7.symbol\xa9kernel.kd\xb5.kernarg_segment_size\x08\xb6.kernarg_segment_align\x20\
    \xde\0\x04\xa5.args\x91\x81\xa5.size\xcc\x40\
    \xa7.symbol\xb1module::kernel.kd\xb5.kernarg_segment_size\x0c\xb6.kernarg_segment_align";

#[test]
fn matches_alignment_by_full_symbol_and_applies_the_hsa_minimum() {
    for (encoded, expected) in [
        (&b"\x08"[..], 16),
        (b"\xd1\x00\x40", 64),
        (b"\xce\0\x01\0\0", 65536),
    ] {
        let descriptor = [METADATA, encoded].concat();
        for (as_section, alignment) in [(true, 4), (true, 8), (false, 4), (false, 8)] {
            let bytes = with_metadata(&descriptor, as_section, alignment);
            for order in [
                SymbolTableOrder::RegularFirst,
                SymbolTableOrder::DynamicFirst,
            ] {
                let symbols = CodeObject::parse(&bytes).unwrap().symbols(order).unwrap();
                assert_eq!(symbols[0].kernarg_alignment, expected);
                assert_eq!(symbols[0].kernarg_segment_size, 16);
            }
        }
    }
}

#[test]
fn early_v3_uses_the_note_size_when_the_descriptor_field_is_reserved() {
    let mut bytes = with_metadata(&[METADATA, b"\x08"].concat(), true, 4);
    bytes[8] = 1; // Code object V3.
    write_u32(&mut bytes, 48, AMDGPU_MACHINE_GFX908);
    write_u32(&mut bytes, 544 + 8, 0);
    let symbols = CodeObject::parse(&bytes)
        .unwrap()
        .symbols(SymbolTableOrder::RegularFirst)
        .unwrap();
    assert_eq!(symbols[0].kernarg_size, 0);
    assert_eq!(symbols[0].kernarg_segment_size, 16); // 12 bytes in the note.
    assert_eq!(symbols[0].kernarg_alignment, 16);
}

#[test]
fn rejects_incomplete_metadata_and_unrepresentable_alignment() {
    let invalid = |descriptor: &[u8]| {
        let bytes = with_metadata(descriptor, true, 4);
        matches!(
            CodeObject::parse(&bytes)
                .unwrap()
                .symbols(SymbolTableOrder::RegularFirst),
            Err(Error::InvalidObject)
        )
    };
    for length in 0..=METADATA.len() {
        assert!(invalid(&METADATA[..length]));
    }
    for value in [&b"\0"[..], b"\x18", b"\xd0\x80", b"\xcf\0\0\0\x01\0\0\0\0"] {
        assert!(invalid(&[METADATA, value].concat()));
    }
}

#[test]
fn metadata_skips_extension_values_and_accepts_equivalent_records() {
    // A top-level vendor array exercises binary, variable and fixed extension,
    // float, nil and boolean values. Multi-byte lengths are big-endian.
    let prefix = b"\xdf\0\0\0\x02\xa6vendor\xdc\0\x08\
        \xc4\x01\xff\xc7\x02\x01ab\xd4\x01z\xca\0\0\0\0\
        \xcb\0\0\0\0\0\0\0\0\xc0\xc2\xc3\
        \xd9\x0eamdhsa.kernels\xdd\0\0\0\x02";
    let record = b"\x83\xa7.symbol\xda\0\x11module::kernel.kd\
        \xb5.kernarg_segment_size\x10\xb6.kernarg_segment_align";
    let descriptor = [&prefix[..], record, b"\x40", record, b"\xd2\0\0\0\x40"].concat();
    let bytes = with_metadata(&descriptor, true, 4);
    let symbols = CodeObject::parse(&bytes)
        .unwrap()
        .symbols(SymbolTableOrder::RegularFirst)
        .unwrap();
    assert_eq!(symbols[0].kernarg_alignment, 64);

    let conflicting = [&prefix[..], record, b"\x20", record, b"\x40"].concat();
    let bytes = with_metadata(&conflicting, true, 4);
    assert!(matches!(
        CodeObject::parse(&bytes)
            .unwrap()
            .symbols(SymbolTableOrder::RegularFirst),
        Err(Error::InvalidObject)
    ));
}

#[test]
fn metadata_requires_typed_unique_fields_and_one_complete_root() {
    for descriptor in [
        &b"\x90"[..],
        b"\x81\0\x90",
        b"\x81\xaeamdhsa.kernels\x80",
        b"\x81\xaeamdhsa.kernels\x91\xc0",
        b"\x81\xa1x\xc1",
        b"\x80\xc0",
    ] {
        let bytes = with_metadata(descriptor, false, 4);
        assert!(matches!(
            CodeObject::parse(&bytes)
                .unwrap()
                .symbols(SymbolTableOrder::RegularFirst),
            Err(Error::InvalidObject)
        ));
    }
    // Add one duplicate to an otherwise complete record, keeping the
    // values identical so only the repeated key makes the record invalid.
    let record = b"\x81\xaeamdhsa.kernels\x91\x84\xa7.symbol\xa1a\
        \xb5.kernarg_segment_size\x10\xb6.kernarg_segment_align\x10";
    for duplicate in [
        &b"\xa7.symbol\xa1a"[..],
        b"\xb5.kernarg_segment_size\x10",
        b"\xb6.kernarg_segment_align\x10",
    ] {
        let bytes = with_metadata(&[record.as_slice(), duplicate].concat(), true, 4);
        assert!(matches!(
            CodeObject::parse(&bytes)
                .unwrap()
                .symbols(SymbolTableOrder::RegularFirst),
            Err(Error::InvalidObject)
        ));
    }
    for section in [true, false] {
        let mut bytes = with_metadata(b"\x80", section, 4);
        // Truncate the enclosing NOTE extent before the first note header ends.
        let header = bytes.len() - if section { 64 } else { 56 };
        write_u64(&mut bytes, header + 32, 8);
        assert!(matches!(
            CodeObject::parse(&bytes)
                .unwrap()
                .symbols(SymbolTableOrder::RegularFirst),
            Err(Error::InvalidObject)
        ));
    }
}

#[test]
fn local_indirect_function_preserves_module_linkage() {
    let mut bytes = gfx1201_code_object();
    let variable = 448 + 2 * 24;
    bytes[variable + 4] = SYMBOL_TYPE_AMDGPU_HSA_INDIRECT_FUNCTION;
    let symbols = CodeObject::parse(&bytes)
        .unwrap()
        .symbols(SymbolTableOrder::RegularFirst)
        .unwrap();
    assert_eq!(symbols[1].kind, SymbolKind::IndirectFunction);
    assert_eq!(symbols[1].linkage, SymbolLinkage::Module);
}
