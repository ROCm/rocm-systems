// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Read argument requirements from LLVM's AMDGPU code object V3+ metadata.
//! Early V3 descriptors omitted the payload size. All omit the alignment.

#![forbid(unsafe_code)]

use crate::{Error, elf};
use std::collections::HashMap;

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) struct KernelArguments {
    pub(super) size: u32,
    pub(super) alignment: u32,
}

/// Keys are full descriptor symbol names, independent of ELF table order.
pub(super) fn kernel_arguments(
    bytes: &[u8],
    layout: elf::Layout,
) -> Result<HashMap<&str, KernelArguments>, Error> {
    let mut arguments = HashMap::new();
    for descriptor in elf::amdgpu_metadata(bytes, layout)? {
        let mut input = MessagePack(descriptor);
        let Item::Map(fields) = input.next()? else {
            return Err(Error::InvalidObject);
        };
        for _ in 0..fields {
            if input.string()? != "amdhsa.kernels" {
                input.skip()?;
                continue;
            }
            let Item::Array(kernels) = input.next()? else {
                return Err(Error::InvalidObject);
            };
            for _ in 0..kernels {
                let (name, requirements) = input.kernel()?;
                if arguments
                    .insert(name, requirements)
                    .is_some_and(|old| old != requirements)
                {
                    return Err(Error::InvalidObject);
                }
            }
        }
        if !input.0.is_empty() {
            return Err(Error::InvalidObject);
        }
    }
    Ok(arguments)
}

enum Item<'a> {
    Map(u32),
    Array(u32),
    String(&'a [u8]),
    Unsigned(u64),
    Other,
}

/// A cursor borrowing the note. Only the name, size and alignment are
/// retained. Other metadata, including the argument list, is skipped in place.
struct MessagePack<'a>(&'a [u8]);

impl<'a> MessagePack<'a> {
    fn kernel(&mut self) -> Result<(&'a str, KernelArguments), Error> {
        let Item::Map(fields) = self.next()? else {
            return Err(Error::InvalidObject);
        };
        let mut name = None;
        let mut size = None;
        let mut alignment = None;
        for _ in 0..fields {
            match self.string()? {
                ".symbol" => {
                    if name.replace(self.string()?).is_some() {
                        return Err(Error::InvalidObject);
                    }
                }
                ".kernarg_segment_size" => {
                    if size.replace(self.integer()?).is_some() {
                        return Err(Error::InvalidObject);
                    }
                }
                ".kernarg_segment_align" => {
                    let value = self.integer()?;
                    if !value.is_power_of_two() || alignment.replace(value).is_some() {
                        return Err(Error::InvalidObject);
                    }
                }
                _ => self.skip()?,
            }
        }
        Ok((
            name.ok_or(Error::InvalidObject)?,
            KernelArguments {
                size: size.ok_or(Error::InvalidObject)?,
                alignment: alignment.ok_or(Error::InvalidObject)?,
            },
        ))
    }

    fn integer(&mut self) -> Result<u32, Error> {
        let Item::Unsigned(value) = self.next()? else {
            return Err(Error::InvalidObject);
        };
        u32::try_from(value).map_err(|_| Error::InvalidObject)
    }

    fn string(&mut self) -> Result<&'a str, Error> {
        let Item::String(bytes) = self.next()? else {
            return Err(Error::InvalidObject);
        };
        std::str::from_utf8(bytes).map_err(|_| Error::InvalidObject)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let (bytes, tail) = self.0.split_at_checked(count).ok_or(Error::InvalidObject)?;
        self.0 = tail;
        Ok(bytes)
    }

    fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    /// Length prefixes have widths of one, two or four bytes.
    fn length(&mut self, width: usize) -> Result<u32, Error> {
        let mut bytes = [0; 4];
        bytes[4 - width..].copy_from_slice(self.take(width)?);
        Ok(u32::from_be_bytes(bytes))
    }

    /// Consume one scalar or container header. `MessagePack` integers are
    /// big-endian. Positive values can also use a signed integer encoding.
    fn next(&mut self) -> Result<Item<'a>, Error> {
        let tag = self.byte()?;
        let skip = match tag {
            0x00..=0x7f => return Ok(Item::Unsigned(u64::from(tag))),
            0x80..=0x8f => return Ok(Item::Map(u32::from(tag & 15))),
            0x90..=0x9f => return Ok(Item::Array(u32::from(tag & 15))),
            0xa0..=0xbf => return Ok(Item::String(self.take(usize::from(tag & 31))?)),
            0xc0 | 0xc2 | 0xc3 | 0xe0..=0xff => 0,
            0xc1 => return Err(Error::InvalidObject),
            0xc4..=0xc6 => self.length(1 << (tag - 0xc4))? as usize,
            0xc7..=0xc9 => {
                let length = self.length(1 << (tag - 0xc7))?;
                self.byte()?; // Extension type.
                length as usize
            }
            0xca => 4,
            0xcb => 8,
            0xcc..=0xd3 => {
                let width = 1 << (tag & 3);
                let bytes = self.take(width)?;
                if tag >= 0xd0 && bytes[0] >= 0x80 {
                    return Ok(Item::Other);
                }
                let mut value = [0; 8];
                value[8 - width..].copy_from_slice(bytes);
                return Ok(Item::Unsigned(u64::from_be_bytes(value)));
            }
            0xd4..=0xd8 => 1 + (1 << (tag - 0xd4)),
            0xd9..=0xdb => {
                let length = self.length(1 << (tag - 0xd9))?;
                return Ok(Item::String(self.take(length as usize)?));
            }
            0xdc | 0xdd => return Ok(Item::Array(self.length(2 << (tag - 0xdc))?)),
            0xde | 0xdf => return Ok(Item::Map(self.length(2 << (tag - 0xde))?)),
        };
        self.take(skip)?;
        Ok(Item::Other)
    }

    /// Count outstanding children instead of recursing on arbitrary extension
    /// fields. Every iteration consumes at least one byte from the note.
    fn skip(&mut self) -> Result<(), Error> {
        let mut pending = 1_u64;
        while pending != 0 {
            let children = match self.next()? {
                Item::Map(entries) => 2 * u64::from(entries),
                Item::Array(entries) => u64::from(entries),
                _ => 0,
            };
            pending = (pending - 1)
                .checked_add(children)
                .ok_or(Error::InvalidObject)?;
        }
        Ok(())
    }
}
