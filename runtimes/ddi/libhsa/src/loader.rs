// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! HSA code-object readers, executable state, and ELF loader integration.
//!
//! Readers first take an owned snapshot of caller memory or a bounded file
//! range. `rocloader` interprets AMD HSA code objects, constructs their rocddi
//! images, and owns executable publication and lifetime. This module owns HSA
//! handles, C ABI queries, and status translation.
//!
//! File readers retain one OS file reference while snapshotting caller bytes;
//! the native handle and cursor remain owned by the application.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

use rocddi::memory::device::MemoryKind;
use rocloader::{
    CodeObject as LoaderCodeObject, Definition, Scope, SymbolKind, SymbolLinkage, SymbolTableOrder,
    Target, VariableAllocation, VariableSegment,
};

use crate::ffi::*;
use crate::lifecycle::{initialized_mut, lock};
use crate::session::HsaSession;
use crate::status::{boundary, map_error};

mod traversal;
use traversal::ExecutableTraversalGate;

/// Keeps executable handles stable across loader traversal callbacks.
/// Acquire this before the lifecycle mutex; callbacks may query that mutex.
pub(crate) static EXECUTABLE_TRAVERSAL: ExecutableTraversalGate = ExecutableTraversalGate::new();

/// Origin retained for loader queries after bytes have been snapshotted.
#[derive(Clone)]
pub(crate) enum ReaderStorage {
    /// Snapshot from caller-owned memory.
    Memory,
    /// Snapshot from a file with a retained source URI.
    File {
        /// Source URI preserved after the descriptor is released.
        uri: Vec<u8>,
    },
}

/// Immutable code-object byte snapshot associated with one reader handle.
pub(crate) struct Reader {
    /// Immutable snapshot independent of caller storage lifetime.
    bytes: Arc<[u8]>,
    /// Source description retained for loader queries.
    storage: ReaderStorage,
}

impl Reader {
    /// Clones the immutable bytes and source description for a load.
    pub(crate) fn snapshot(&self) -> (Arc<[u8]>, ReaderStorage) {
        (self.bytes.clone(), self.storage.clone())
    }

    /// Takes an immutable bounded snapshot using one retained native file.
    pub(crate) fn snapshot_file(
        file: &std::fs::File,
        offset: usize,
        size: usize,
    ) -> Result<Self, Status> {
        if size == 0 {
            return Err(INVALID_CODE_OBJECT);
        }
        // Reject an incomplete object before allocating its advertised size.
        // A truncated object can also race the positional read below.
        let file_size = file.metadata().map_err(|_| INVALID_FILE)?.len();
        if (offset as u64)
            .checked_add(size as u64)
            .is_none_or(|end| end > file_size)
        {
            return Err(INVALID_CODE_OBJECT);
        }
        if size > isize::MAX as usize {
            return Err(OUT_OF_RESOURCES);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| OUT_OF_RESOURCES)?;
        bytes.resize(size, 0);
        rocddi::host::file::read_exact_at(file, &mut bytes, offset as u64).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                INVALID_CODE_OBJECT
            } else {
                INVALID_FILE
            }
        })?;
        let storage = crate::platform::code_object_file_uri(file, offset, size)
            .map_or(ReaderStorage::Memory, |uri| ReaderStorage::File { uri });
        Ok(Self {
            bytes: bytes.into(),
            storage,
        })
    }

    /// Owns a snapshot supplied directly by an HSA caller.
    pub(crate) fn from_memory(bytes: Vec<u8>) -> Self {
        Self {
            bytes: bytes.into(),
            storage: ReaderStorage::Memory,
        }
    }
}

/// Parsed code-object metadata cached independently of any executable load.
pub(crate) struct CodeObjectRecord {
    /// Immutable ELF bytes shared with readers and executable loads.
    pub(crate) bytes: Arc<[u8]>,
    /// Symbol name to public handle mapping.
    pub(crate) names: HashMap<String, u64>,
    /// Public symbol handles in enumeration order.
    pub(crate) symbol_handles: Vec<u64>,
    /// Whether symbols have already been parsed and published.
    pub(crate) symbols_initialized: bool,
}

/// HSA-visible symbol facts belonging to one parsed code object.
pub(crate) struct CodeSymbol {
    /// Public handle of the containing code object.
    pub(crate) code_object: u64,
    /// Symbol name reported by HSA queries.
    pub(crate) name: String,
    /// Module name reported by HSA queries.
    pub(crate) module_name: String,
    /// HSA kernel, variable, or indirect-function kind.
    pub(crate) kind: u32,
    /// HSA program or module linkage.
    pub(crate) linkage: u32,
    /// Whether this record defines rather than references a symbol.
    pub(crate) is_definition: bool,
    /// HSA variable allocation scope.
    pub(crate) allocation: u32,
    /// HSA variable memory segment.
    pub(crate) segment: u32,
    /// Required variable alignment in bytes.
    pub(crate) alignment: u32,
    /// Symbol byte size.
    pub(crate) size: u32,
    /// Whether a variable is read-only.
    pub(crate) is_const: bool,
    /// Kernel argument segment byte size.
    pub(crate) kernarg_segment_size: u32,
    /// Kernel argument segment alignment.
    pub(crate) kernarg_alignment: u32,
    /// Kernel group segment byte size.
    pub(crate) group_size: u32,
    /// Kernel private segment byte size.
    pub(crate) private_size: u32,
    /// Whether kernel calls may require dynamic stack space.
    pub(crate) dynamic_callstack: bool,
    /// Kernel calling convention identifier.
    pub(crate) call_convention: u32,
    /// Kernel wavefront width.
    pub(crate) wavefront_size: u32,
}

/// ABI metadata kept alongside an owned image in the loader executable.
pub(crate) struct LoadedMetadata {
    /// Public loaded-object handle.
    pub(crate) handle: u64,
    /// Agent whose device holds this loaded image.
    pub(crate) agent: HsaAgent,
    /// Public loaded-object type.
    pub(crate) kind: u32,
    /// Source URI reported to loader clients.
    pub(crate) uri: Vec<u8>,
}

/// Loader owner for an executable or code object.
type LoadedObject = rocloader::LoadedObject<LoadedMetadata>;

/// HSA profile and rounding policy around the reusable executable owner.
pub(crate) struct ExecutableRecord {
    /// HSA profile selected at creation.
    pub(crate) profile: u32,
    /// Default floating-point rounding mode.
    pub(crate) default_rounding: u32,
    /// Stable native debugger maps; unlinked before any image owner drops.
    pub(crate) debugger: crate::debugger::ExecutableDebugInfo,
    /// Loader-owned images and scoped symbol index.
    pub(crate) core: rocloader::Executable<LoadedMetadata>,
}

impl Drop for ExecutableRecord {
    fn drop(&mut self) {
        self.debugger.unpublish();
    }
}

/// Resolves a complete range in a loaded executable to its CPU mapping.
pub(crate) fn loaded_host_range(
    loader: &LoaderState,
    address: usize,
    size: usize,
) -> Result<Option<usize>, Status> {
    Ok(loaded_host_mapping(loader, address, size)?.map(|(host, _)| host))
}

/// Resolves live loader backing and its local-memory owner, if any.
/// A caller-owned image's read-only inspection snapshot is never a mapping.
pub(crate) fn loaded_host_mapping(
    loader: &LoaderState,
    address: usize,
    size: usize,
) -> Result<Option<(usize, Option<HsaAgent>)>, Status> {
    for object in loader.executables.values().flat_map(|e| e.core.loaded()) {
        match object.image.host_range(address as u64, size) {
            Ok(Some(host)) => {
                let owner = (object.metadata.kind == LOADER_OBJECT_KIND_AGENT)
                    .then_some(object.metadata.agent);
                return Ok(Some((host, owner)));
            }
            Ok(None) => {}
            Err(rocloader::Error::InvalidRange) => return Err(INVALID_ALLOCATION),
            Err(error) => return Err(map_loader_error(error)),
        }
    }
    Ok(None)
}

/// Resolves a loaded address for read-only inspection. Caller-owned mappings
/// may change CPU permissions, so look up their readable alias at query time.
pub(crate) fn loaded_query_host_range(
    runtime: &HsaSession,
    address: usize,
) -> Result<Option<usize>, Status> {
    let device = address as u64;
    let Some(object) = runtime
        .loader
        .executables
        .values()
        .flat_map(|executable| executable.core.loaded())
        .find(|object| object.image.contains(device))
    else {
        return Ok(None);
    };
    if let Some(host) = object
        .image
        .host_range(device, 1)
        .map_err(map_loader_error)?
    {
        return Ok(Some(host));
    }
    if let Ok(Some(host)) =
        crate::memory::pointer::registered_host_address(runtime, address, 1, ACCESS_PERMISSION_RO)
    {
        return Ok(Some(host));
    }
    // For a device-only or unknown mapping, only the relocated snapshot
    // is safe to inspect. It cannot reflect later writes to the destination.
    object
        .image
        .query_host_range(device, 1)
        .map_err(map_loader_error)
}

/// Maps an HSA symbol handle to its loader-owned executable and agent scope.
pub(crate) struct SymbolReference {
    /// Public executable handle that owns this symbol.
    pub(crate) executable: u64,
    /// Agent scope of this symbol, if any.
    pub(crate) agent: HsaAgent,
}

/// HSA handles around code objects and rocloader-owned executables.
pub(crate) struct LoaderState {
    /// Parsed code objects indexed by public handle.
    pub(crate) code_objects: HashMap<u64, CodeObjectRecord>,
    /// Code-object symbols indexed by public handle.
    pub(crate) code_symbols: HashMap<u64, CodeSymbol>,
    /// Caller-supplied code-object readers.
    pub(crate) readers: HashMap<u64, Reader>,
    /// Executable owners indexed by public handle.
    pub(crate) executables: HashMap<u64, ExecutableRecord>,
    /// Symbols published from loaded executables.
    pub(crate) symbols: HashMap<u64, SymbolReference>,
}

impl LoaderState {
    /// Initializes the code-object and executable handle registries.
    pub(crate) fn new() -> Self {
        Self {
            code_objects: HashMap::new(),
            code_symbols: HashMap::new(),
            readers: HashMap::new(),
            executables: HashMap::new(),
            symbols: HashMap::new(),
        }
    }

    /// Drops HSA symbol handles before their executable and reader owners.
    /// The caller must first establish `can_release()`.
    pub(crate) fn clear(&mut self) {
        self.symbols.clear();
        self.executables.clear();
        self.readers.clear();
        self.code_symbols.clear();
        self.code_objects.clear();
    }

    /// Whether all executable publication work has conclusively retired.
    pub(crate) fn can_release(&self) -> bool {
        self.executables
            .values()
            .all(|executable| executable.core.can_release())
    }

    /// Registers a caller-owned code-object reader snapshot.
    pub(crate) fn insert_reader(&mut self, handle: u64, reader: Reader) {
        self.readers.insert(handle, reader);
    }

    /// Retires a reader snapshot by public handle.
    pub(crate) fn remove_reader(&mut self, handle: u64) -> bool {
        self.readers.remove(&handle).is_some()
    }
}

pub(crate) mod code_object;
pub(crate) mod executable;
pub(crate) mod query;

pub(crate) use code_object::map_loader_error;

#[cfg(any(test, not(hsa_tool_dispatch)))]
/// Returns the loader extension functions in public ABI table order.
pub(crate) fn loader_extension_table() -> [usize; 9] {
    [
        crate::api::loader::query::hsa_ven_amd_loader_query_host_address as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_query_segment_descriptors as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_query_executable as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_executable_iterate_loaded_code_objects as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_loaded_code_object_get_info as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_code_object_reader_create_from_file_with_offset_size as *const ()
            as usize,
        crate::api::loader::query::hsa_ven_amd_loader_iterate_executables as *const () as usize,
        crate::api::loader::query::hsa_ven_amd_loader_code_object_reader_get_load_size as *const () as usize,
        crate::api::loader::executable::state::hsa_ven_amd_loader_executable_load_agent_code_object_at_address as *const () as usize,
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
