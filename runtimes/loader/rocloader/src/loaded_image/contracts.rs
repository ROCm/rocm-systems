// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Executable state and range contracts independent of a native device.

use super::*;
use crate::{Definition, Executable, LoadedObject, Scope, VariableAllocation, VariableSegment};

fn object(base: u64, host: Option<usize>) -> LoadedObject<u64> {
    LoadedObject {
        image: LoadedImage {
            publication: None,
            host_base: host,
            device_base: base,
            size: 8,
            virtual_base: 0,
            code_object: Arc::from(crate::test_support::gfx1201_code_object()),
            segments: Vec::new(),
        },
        metadata: base,
    }
}

fn definition(name: &str, scope: Scope, id: u64) -> Definition {
    Definition {
        symbol: Symbol::external_variable(
            name,
            0x1000 + id,
            VariableAllocation::Program,
            VariableSegment::Global,
        ),
        scope,
        id,
    }
}

#[test]
fn rejected_batches_leave_image_ownership_and_all_symbol_indexes_unchanged() {
    let mut executable = Executable::new(false);
    let agent = Scope::Agent(1);
    executable
        .define_external(definition("shared", agent, 1))
        .unwrap();
    let mut declaration = definition("other", Scope::Program, 3);
    declaration.symbol.is_definition = false;
    assert!(matches!(
        executable.define_external(definition("other", agent, 1)),
        Err(Error::AlreadyDefined)
    ));
    assert!(matches!(
        executable.define_external(definition("shared", agent, 3)),
        Err(Error::AlreadyDefined)
    ));
    for last in [
        definition("shared", agent, 3),
        definition("other", agent, 1),
        definition("first", Scope::Program, 3),
        definition("other", agent, 2),
        declaration,
    ] {
        let is_definition = last.symbol.is_definition;
        let pending = object(0x1000, None);
        let source = Arc::downgrade(&pending.image.code_object);
        let result = executable.commit(
            true,
            pending,
            vec![definition("first", Scope::Program, 2), last],
        );
        if is_definition {
            assert!(matches!(result, Err(Error::AlreadyDefined)));
        } else {
            assert!(matches!(result, Err(Error::InvalidObject)));
        }
        assert!(source.upgrade().is_none());
        assert!(executable.loaded().is_empty());
        assert_eq!(executable.symbol_ids(), [1]);
        assert!(executable.symbol(2).is_none());
        assert_eq!(executable.symbol_id("first", Scope::Program), None);
        assert_eq!(executable.resolve("shared", 1), Some(0x1001));
        assert_eq!(executable.resolve("shared", 2), None);
        executable.can_load(true).unwrap();
    }
    let mut declaration = definition("other", agent, 3);
    declaration.symbol.is_definition = false;
    assert!(matches!(
        executable.define_external(declaration),
        Err(Error::InvalidObject)
    ));
    executable
        .commit(
            false,
            object(0x2000, None),
            vec![definition("shared", Scope::Agent(2), 2)],
        )
        .unwrap();
    assert_eq!(executable.resolve("shared", 2), Some(0x1002));
    executable
        .commit(
            true,
            object(0x3000, None),
            vec![definition("shared", Scope::Program, 3)],
        )
        .unwrap();
    assert_eq!(executable.symbol_ids(), [1, 2, 3]);
    assert_eq!(executable.loaded()[0].metadata, 0x2000);
    assert_eq!(executable.loaded()[1].metadata, 0x3000);
    for id in [1, 2, 3] {
        assert_eq!(executable.resolve("shared", id), Some(0x1003));
    }
    assert!(matches!(
        executable.can_load(true),
        Err(Error::ProgramAlreadyLoaded)
    ));
    executable.can_load(false).unwrap();
    assert!(matches!(executable.finish_freeze(), Err(Error::Busy)));
    assert!(executable.begin_freeze().unwrap().is_empty());
    executable.finish_freeze().unwrap();
    assert!(matches!(executable.can_load(false), Err(Error::Frozen)));
    assert!(matches!(
        executable.define_external(definition("new", agent, 4)),
        Err(Error::Frozen)
    ));
    assert!(matches!(executable.finish_freeze(), Err(Error::Busy)));
    assert!(executable.is_frozen());
    assert!(Executable::<()>::new(true).is_frozen());
}

#[test]
fn range_lookup_uses_the_first_byte_and_requires_the_complete_extent() {
    let host = [0u8; 8];
    let ptr = host.as_ptr() as usize;
    let mut executable = Executable::new(false);
    executable.commit(false, object(8, None), vec![]).unwrap();
    executable
        .commit(false, object(16, Some(ptr)), vec![])
        .unwrap();
    for address in (7..=24).chain([u64::MAX]) {
        for size in (0..=9).chain([usize::MAX]) {
            let check = |result: Result<Option<usize>, Error>| {
                if (8..24).contains(&address) {
                    let offset = usize::try_from(address % 8).unwrap();
                    if size > 8 - offset {
                        assert!(matches!(result, Err(Error::InvalidRange)));
                    } else {
                        assert_eq!(result.unwrap(), (address >= 16).then_some(ptr + offset));
                    }
                } else {
                    assert_eq!(result.unwrap(), None);
                }
            };
            check(executable.host_range(address, size));
            for loaded in executable.loaded() {
                let inside = (loaded.metadata..loaded.metadata + 8).contains(&address);
                assert_eq!(loaded.image.contains(address), inside);
                let queried = loaded.image.query_host_range(address, size);
                if inside {
                    check(queried);
                } else {
                    assert_eq!(queried.unwrap(), None);
                }
            }
        }
    }
}
