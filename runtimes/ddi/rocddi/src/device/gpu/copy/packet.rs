// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! SDMA packet encoders for the qualified GPU target dialects.

use super::{
    COPY_PACKET_BYTES, FILL_COMMAND_BYTES, FILL_PACKET_BYTES, GCR_INVALIDATE, GCR_PACKET_BYTES,
    GCR_WRITEBACK, GFX1250_GCR_PACKET_BYTES, GpuCopyOptions, GpuCopySignalOperation,
    MAX_COPY_PACKET_BYTES, SDMA_CONST_FILL_DWORD, SDMA_COPY_LINEAR, SDMA_COPY_SWAP,
    SDMA_SIGNAL_ADD64, SDMA_SIGNAL_SUB64, SDMA_SIGNAL_WRITE64, SDMA_TIMESTAMP_GET_GLOBAL_GFX9,
    SDMA_TIMESTAMP_GET_GLOBAL_SYS, SDMA_USER_GCR, SWAP_PACKET_BYTES, SdmaProtocol,
    TIMESTAMP_PACKET_BYTES,
};

fn encode_cache_envelope(command: &mut [u32], trailing_gcr: usize) {
    command.fill(0);
    command[0] = SDMA_USER_GCR;
    command[2] = GCR_WRITEBACK | GCR_INVALIDATE;
    command[trailing_gcr] = SDMA_USER_GCR;
    command[trailing_gcr + 2] = GCR_WRITEBACK;
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet addresses are deliberately split into their low and high dwords"
)]
fn encode_copy_packet(
    command: &mut [u32],
    offset: usize,
    destination: u64,
    source: u64,
    size: u32,
) {
    command[offset] = SDMA_COPY_LINEAR;
    command[offset + 1] = size - 1;
    command[offset + 3] = source as u32;
    command[offset + 4] = (source >> 32) as u32;
    command[offset + 5] = destination as u32;
    command[offset + 6] = (destination >> 32) as u32;
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the packet address is deliberately split into low and high dwords"
)]
fn encode_fill(command: &mut [u32], destination: u64, value: u32, count: u32) {
    encode_cache_envelope(command, 10);
    command[5] = SDMA_CONST_FILL_DWORD;
    command[6] = destination as u32;
    command[7] = (destination >> 32) as u32;
    command[8] = value;
    command[9] = (count - 1) * 4;
}

fn encode_gfx1250_cache_envelope(command: &mut [u32], trailing_gcr: usize) {
    command.fill(0);
    command[0] = SDMA_USER_GCR;
    command[3] = (1 << 4) | (1 << 14);
    command[trailing_gcr] = SDMA_USER_GCR;
    command[trailing_gcr + 3] = (1 << 4) | (1 << 15);
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet addresses are deliberately split into low and high dwords"
)]
fn encode_gfx1250_copy_packet(
    command: &mut [u32],
    offset: usize,
    destination: u64,
    source: u64,
    size: u32,
) {
    command[offset] = SDMA_COPY_LINEAR | (1 << 28);
    command[offset + 1] = size - 1;
    command[offset + 2] = (3 << 18) | (3 << 26);
    command[offset + 3] = source as u32;
    command[offset + 4] = (source >> 32) as u32;
    command[offset + 5] = destination as u32;
    command[offset + 6] = (destination >> 32) as u32;
}

fn encode_gfx1250_copy(
    command: &mut [u32],
    destination: u64,
    source: u64,
    size: u32,
    timing: Option<TimingAddresses>,
) -> u64 {
    let copy_offset = 6 + usize::from(timing.is_some_and(|timing| timing.start.is_some())) * 3;
    let end_offset = copy_offset + COPY_PACKET_BYTES / 4;
    let trailing_gcr = end_offset + usize::from(timing.is_some()) * 3;
    encode_gfx1250_cache_envelope(command, trailing_gcr);
    if let Some(start) = timing.and_then(|timing| timing.start) {
        encode_timestamp(command, 6, start);
    }
    encode_gfx1250_copy_packet(command, copy_offset, destination, source, size);
    if let Some(timing) = timing {
        encode_timestamp(command, end_offset, timing.end);
    }
    ((trailing_gcr + GFX1250_GCR_PACKET_BYTES / 4) * 4) as u64
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet address is deliberately split into low and high dwords"
)]
fn encode_gfx1250_fill(command: &mut [u32], destination: u64, value: u32, count: u32) -> u64 {
    let trailing_gcr = 6 + FILL_PACKET_BYTES / 4;
    encode_gfx1250_cache_envelope(command, trailing_gcr);
    command[6] = SDMA_CONST_FILL_DWORD | (3 << 24) | (1 << 29);
    command[7] = destination as u32;
    command[8] = (destination >> 32) as u32;
    command[9] = value;
    command[10] = (count - 1) * 4;
    ((trailing_gcr + GFX1250_GCR_PACKET_BYTES / 4) * 4) as u64
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet addresses are deliberately split into low and high dwords"
)]
fn encode_gfx1250_swap(
    command: &mut [u32],
    address_a: u64,
    address_b: u64,
    size: u32,
    timing: Option<TimingAddresses>,
) -> u64 {
    let swap_offset = 6 + usize::from(timing.is_some_and(|timing| timing.start.is_some())) * 3;
    let end_offset = swap_offset + SWAP_PACKET_BYTES / 4;
    let trailing_gcr = end_offset + usize::from(timing.is_some()) * 3;
    encode_gfx1250_cache_envelope(command, trailing_gcr);
    if let Some(start) = timing.and_then(|timing| timing.start) {
        encode_timestamp(command, 6, start);
    }
    command[swap_offset] = SDMA_COPY_SWAP;
    command[swap_offset + 1] = size - 1;
    command[swap_offset + 2] = (3 << 18) | (3 << 26);
    command[swap_offset + 3] = address_a as u32;
    command[swap_offset + 4] = (address_a >> 32) as u32;
    command[swap_offset + 5] = address_b as u32;
    command[swap_offset + 6] = (address_b >> 32) as u32;
    if let Some(timing) = timing {
        encode_timestamp(command, end_offset, timing.end);
    }
    ((trailing_gcr + GFX1250_GCR_PACKET_BYTES / 4) * 4) as u64
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet addresses and operands are deliberately split into dwords"
)]
fn encode_gfx1250_controlled(
    command: &mut [u32],
    destination: u64,
    source: u64,
    size: u32,
    swap: bool,
    options: GpuCopyOptions,
    timing: Option<TimingAddresses>,
) -> u64 {
    let packet_offset = 6 + usize::from(timing.is_some_and(|timing| timing.start.is_some())) * 3;
    let copy_offset = packet_offset + 1 + usize::from(options.wait.is_some()) * 7;
    let signal_offset = copy_offset + 6;
    let end_offset = signal_offset + usize::from(options.signal.is_some()) * 5;
    let trailing_gcr = end_offset + usize::from(timing.is_some()) * 3;
    encode_gfx1250_cache_envelope(command, trailing_gcr);
    if let Some(start) = timing.and_then(|timing| timing.start) {
        encode_timestamp(command, 6, start);
    }

    command[packet_offset] = (if swap {
        SDMA_COPY_SWAP
    } else {
        SDMA_COPY_LINEAR
    }) | u32::from(options.indirect_source) << 20
        | u32::from(options.indirect_destination) << 21
        | u32::from(options.wait.is_some()) << 30
        | u32::from(options.signal.is_some()) << 31;
    if let Some(wait) = options.wait {
        let offset = packet_offset + 1;
        command[offset] = u32::from(wait.function) | (3 << 18);
        command[offset + 1] = wait.address as u32;
        command[offset + 2] = (wait.address >> 32) as u32;
        command[offset + 3] = wait.reference as u32;
        command[offset + 4] = (wait.reference >> 32) as u32;
        command[offset + 5] = wait.mask as u32;
        command[offset + 6] = (wait.mask >> 32) as u32;
    }
    command[copy_offset] = size - 1;
    command[copy_offset + 1] = if options.indirect_source || options.indirect_destination {
        (3 << 10) | (3 << 18) | (3 << 26)
    } else {
        (3 << 18) | (3 << 26)
    };
    command[copy_offset + 2] = source as u32;
    command[copy_offset + 3] = (source >> 32) as u32;
    command[copy_offset + 4] = destination as u32;
    command[copy_offset + 5] = (destination >> 32) as u32;
    if let Some(signal) = options.signal {
        command[signal_offset] = (match signal.operation {
            GpuCopySignalOperation::Write => SDMA_SIGNAL_WRITE64,
            GpuCopySignalOperation::Add => SDMA_SIGNAL_ADD64,
            GpuCopySignalOperation::Subtract => SDMA_SIGNAL_SUB64,
        }) | (3 << 18);
        command[signal_offset + 1] = signal.address as u32;
        command[signal_offset + 2] = (signal.address >> 32) as u32;
        command[signal_offset + 3] = signal.data as u32;
        command[signal_offset + 4] = (signal.data >> 32) as u32;
    }
    if let Some(timing) = timing {
        encode_timestamp(command, end_offset, timing.end);
    }
    ((trailing_gcr + GFX1250_GCR_PACKET_BYTES / 4) * 4) as u64
}

/// Optional GPU timestamp destinations for one encoded command.
#[derive(Clone, Copy)]
pub(super) struct TimingAddresses {
    /// First-packet timestamp address, when start timing is requested.
    pub(super) start: Option<u64>,
    /// Address written after the last packet.
    pub(super) end: u64,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packet addresses are deliberately split into their low and high dwords"
)]
fn encode_timestamp(command: &mut [u32], offset: usize, address: u64) {
    command[offset] = SDMA_TIMESTAMP_GET_GLOBAL_SYS;
    command[offset + 1] = address as u32;
    command[offset + 2] = (address >> 32) as u32;
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the timestamp address is deliberately split into low and high dwords"
)]
fn encode_legacy_timestamp(command: &mut [u32], offset: usize, address: u64) {
    command[offset] = SDMA_TIMESTAMP_GET_GLOBAL_GFX9;
    command[offset + 1] = address as u32;
    command[offset + 2] = (address >> 32) as u32;
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the fence address is deliberately split into low and high dwords"
)]
pub(super) fn encode_fence(words: &mut [u32], address: u64, protocol: SdmaProtocol) {
    words[0] = match protocol {
        SdmaProtocol::Gfx9 => 5,
        SdmaProtocol::Gfx10 | SdmaProtocol::Gfx11 => 5 | (3 << 16),
        SdmaProtocol::Gfx12_0 => 5 | (3 << 16) | (1 << 20),
        SdmaProtocol::Gfx12_5 => 5 | (3 << 16) | (1 << 20) | (3 << 24),
    };
    words[1] = address as u32;
    words[2] = (address >> 32) as u32;
    words[3] = 1;
}

fn encode_gfx9_transfer(
    words: &mut [u32],
    destination: u64,
    source: u64,
    size: u32,
    timing: Option<TimingAddresses>,
    opcode: u32,
) -> u64 {
    words.fill(0);
    let mut offset = 0;
    if let Some(start) = timing.and_then(|timing| timing.start) {
        encode_legacy_timestamp(words, offset, start);
        offset += TIMESTAMP_PACKET_BYTES / 4;
    }
    encode_copy_packet(words, offset, destination, source, size);
    words[offset] = opcode;
    offset += COPY_PACKET_BYTES / 4;
    if let Some(timing) = timing {
        encode_legacy_timestamp(words, offset, timing.end);
        offset += TIMESTAMP_PACKET_BYTES / 4;
    }
    (offset * 4) as u64
}

// One cache envelope covers a contiguous, non-overlapping range. Only
// GFX12.0 submissions can contain more than one COPY_LINEAR packet.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the packet limit fits u32 and a command has at most 16 packets"
)]
fn encode_copy(
    command: &mut [u32],
    destination: u64,
    source: u64,
    size: u32,
    timing: Option<TimingAddresses>,
) -> u64 {
    let start = timing.and_then(|timing| timing.start);
    let copy_offset =
        GCR_PACKET_BYTES / 4 + usize::from(start.is_some()) * TIMESTAMP_PACKET_BYTES / 4;
    let packets = size.div_ceil(MAX_COPY_PACKET_BYTES as u32) as usize;
    let end_offset = copy_offset + packets * COPY_PACKET_BYTES / 4;
    let trailing_gcr = end_offset + usize::from(timing.is_some()) * TIMESTAMP_PACKET_BYTES / 4;
    let words = trailing_gcr + GCR_PACKET_BYTES / 4;
    encode_cache_envelope(command, trailing_gcr);
    // GFX10 through GFX12.0 use the OSS5 timestamp layout without a scope
    // field. System scope is part of the GFX12.5 packet dialect.
    if let Some(start) = start {
        encode_legacy_timestamp(command, GCR_PACKET_BYTES / 4, start);
    }
    for index in 0..packets {
        let offset = index as u64 * MAX_COPY_PACKET_BYTES;
        let bytes = (u64::from(size) - offset).min(MAX_COPY_PACKET_BYTES) as u32;
        encode_copy_packet(
            command,
            copy_offset + index * COPY_PACKET_BYTES / 4,
            destination + offset,
            source + offset,
            bytes,
        );
    }
    if let Some(timing) = timing {
        encode_legacy_timestamp(command, end_offset, timing.end);
    }
    (words * 4) as u64
}

/// Native SDMA operation encoded for either queue transport.
#[derive(Clone, Copy)]
pub(super) enum SdmaCommand {
    /// Copies bytes from source to destination.
    Copy {
        destination: u64,
        source: u64,
        size: u32,
        options: GpuCopyOptions,
    },
    /// Writes a dword value to a consecutive destination range.
    Fill {
        destination: u64,
        value: u32,
        count: u32,
    },
    /// Exchanges equal-sized source and destination ranges.
    Swap {
        address_a: u64,
        address_b: u64,
        size: u32,
        options: GpuCopyOptions,
    },
}

impl SdmaCommand {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "SDMA packet addresses are split deliberately into low and high dwords"
    )]
    pub(super) fn encode(
        &self,
        words: &mut [u32],
        timing: Option<TimingAddresses>,
        protocol: SdmaProtocol,
    ) -> u64 {
        match *self {
            Self::Copy {
                destination,
                source,
                size,
                options,
            } => match protocol {
                SdmaProtocol::Gfx9 => {
                    debug_assert!(options.is_plain());
                    encode_gfx9_transfer(words, destination, source, size, timing, SDMA_COPY_LINEAR)
                }
                SdmaProtocol::Gfx10 | SdmaProtocol::Gfx11 | SdmaProtocol::Gfx12_0 => {
                    debug_assert!(options.is_plain());
                    encode_copy(words, destination, source, size, timing)
                }
                SdmaProtocol::Gfx12_5 => {
                    if options.is_plain() {
                        encode_gfx1250_copy(words, destination, source, size, timing)
                    } else {
                        encode_gfx1250_controlled(
                            words,
                            destination,
                            source,
                            size,
                            false,
                            options,
                            timing,
                        )
                    }
                }
            },
            Self::Fill {
                destination,
                value,
                count,
            } => {
                debug_assert!(timing.is_none());
                match protocol {
                    SdmaProtocol::Gfx9 => {
                        words.fill(0);
                        words[0] = SDMA_CONST_FILL_DWORD;
                        words[1] = destination as u32;
                        words[2] = (destination >> 32) as u32;
                        words[3] = value;
                        words[4] = (count - 1) * 4;
                        FILL_PACKET_BYTES as u64
                    }
                    SdmaProtocol::Gfx10 | SdmaProtocol::Gfx11 | SdmaProtocol::Gfx12_0 => {
                        encode_fill(words, destination, value, count);
                        FILL_COMMAND_BYTES as u64
                    }
                    SdmaProtocol::Gfx12_5 => encode_gfx1250_fill(words, destination, value, count),
                }
            }
            Self::Swap {
                address_a,
                address_b,
                size,
                options,
            } => {
                if matches!(protocol, SdmaProtocol::Gfx9) {
                    debug_assert!(options.is_plain());
                    encode_gfx9_transfer(words, address_b, address_a, size, timing, SDMA_COPY_SWAP)
                } else if options.is_plain() {
                    encode_gfx1250_swap(words, address_a, address_b, size, timing)
                } else {
                    encode_gfx1250_controlled(
                        words, address_b, address_a, size, true, options, timing,
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{COMMAND_BYTES, TIMED_COMMAND_BYTES};
    use super::*;

    #[test]
    fn gfx9_indirect_timing_retains_both_timestamp_destinations() {
        let copy = SdmaCommand::Copy {
            destination: 0x1000,
            source: 0x2000,
            size: 64,
            options: GpuCopyOptions::default(),
        };
        let mut words = [0; 64];
        let length = copy.encode(
            &mut words,
            Some(TimingAddresses {
                start: Some(0x1_0000_3000),
                end: 0x2_0000_4000,
            }),
            SdmaProtocol::Gfx9,
        );
        assert_eq!(
            length,
            (COPY_PACKET_BYTES + 2 * TIMESTAMP_PACKET_BYTES) as u64
        );
        assert_eq!(&words[..3], &[0x20d, 0x3000, 1]);
        assert_eq!(&words[10..13], &[0x20d, 0x4000, 2]);
        let length = copy.encode(
            &mut words,
            Some(TimingAddresses {
                start: None,
                end: 0x2_0000_4000,
            }),
            SdmaProtocol::Gfx9,
        );
        assert_eq!(length, (COPY_PACKET_BYTES + TIMESTAMP_PACKET_BYTES) as u64);
        assert_eq!(&words[7..10], &[0x20d, 0x4000, 2]);
    }

    #[test]
    fn gfx1201_linear_copy_encodes_system_cache_controls_and_full_addresses() {
        let mut command = [u32::MAX; COMMAND_BYTES / 4];
        encode_copy(
            &mut command,
            0x1234_5678_9abc_def0,
            0xfeed_face_cafe_babe,
            4096,
            None,
        );
        assert_eq!(command[0], SDMA_USER_GCR);
        assert_eq!(command[2], GCR_WRITEBACK | GCR_INVALIDATE);
        assert_eq!(
            command[5..12],
            [
                1,
                4095,
                0,
                0xcafe_babe,
                0xfeed_face,
                0x9abc_def0,
                0x1234_5678
            ]
        );
        assert_eq!(command[12], SDMA_USER_GCR);
        assert_eq!(command[14], GCR_WRITEBACK);
        assert_eq!(command[16], 0);
    }

    #[test]
    fn gfx1201_timed_copy_brackets_packets_with_global_gpu_timestamps() {
        let copy = SdmaCommand::Copy {
            destination: 0x1234_5678_9abc_def0,
            source: 0xfeed_face_cafe_babe,
            size: 64,
            options: GpuCopyOptions::default(),
        };
        let mut command = [u32::MAX; TIMED_COMMAND_BYTES / 4];
        let byte_length = copy.encode(
            &mut command,
            Some(TimingAddresses {
                start: Some(0xaabb_ccdd_1122_3344),
                end: 0x5566_7788_99aa_bbcc,
            }),
            SdmaProtocol::Gfx12_0,
        );
        assert_eq!(byte_length, TIMED_COMMAND_BYTES as u64);
        assert_eq!(command[0], SDMA_USER_GCR);
        assert_eq!(command[2], GCR_WRITEBACK | GCR_INVALIDATE);
        assert_eq!(
            &command[5..18],
            &[
                0x0000_020d,
                0x1122_3344,
                0xaabb_ccdd,
                SDMA_COPY_LINEAR,
                63,
                0,
                0xcafe_babe,
                0xfeed_face,
                0x9abc_def0,
                0x1234_5678,
                0x0000_020d,
                0x99aa_bbcc,
                0x5566_7788,
            ]
        );
        assert_eq!(command[18], SDMA_USER_GCR);
        assert_eq!(command[20], GCR_WRITEBACK);
        assert_eq!(&command[21..], &[0, 0]);

        let byte_length = copy.encode(
            &mut command,
            Some(TimingAddresses {
                start: None,
                end: 0x5566_7788_99aa_bbcc,
            }),
            SdmaProtocol::Gfx12_0,
        );
        assert_eq!(
            byte_length,
            (TIMED_COMMAND_BYTES - TIMESTAMP_PACKET_BYTES) as u64
        );
        assert_eq!(command[5], SDMA_COPY_LINEAR);
        assert_eq!(command[12], 0x0000_020d);
        assert_eq!(command[15], SDMA_USER_GCR);
        assert_eq!(&command[20..], &[0, 0, 0]);
    }

    #[test]
    fn gfx1201_fill_encodes_dword_count_and_cache_controls() {
        let mut command = [u32::MAX; COMMAND_BYTES / 4];
        encode_fill(&mut command, 0x1234_5678_9abc_def0, 0xaabb_ccdd, 1024);
        assert_eq!(command[0], SDMA_USER_GCR);
        assert_eq!(command[2], GCR_WRITEBACK | GCR_INVALIDATE);
        assert_eq!(command[5], SDMA_CONST_FILL_DWORD);
        assert_eq!(
            command[6..10],
            [0x9abc_def0, 0x1234_5678, 0xaabb_ccdd, 4092]
        );
        assert_eq!(command[10], SDMA_USER_GCR);
        assert_eq!(command[12], GCR_WRITEBACK);
        assert_eq!(command[14], 0);
    }
}

#[cfg(test)]
mod rdna_tests {
    use super::*;

    #[test]
    fn rdna_copy_orders_cache_controls_and_uses_the_pre_gfx12_fence() {
        for protocol in [SdmaProtocol::Gfx10, SdmaProtocol::Gfx11] {
            let mut words = [0; 32];
            let length = SdmaCommand::Copy {
                destination: 0x2000,
                source: 0x1000,
                size: 64,
                options: GpuCopyOptions::default(),
            }
            .encode(&mut words, None, protocol);
            assert_eq!(length, 68);
            assert_eq!(words[0], 0x111);
            assert_eq!(&words[5..12], &[1, 63, 0, 0x1000, 0, 0x2000, 0]);
            assert_eq!(words[12], 0x111);
            encode_fence(&mut words[17..], 0x1234_0000_1000, protocol);
            assert_eq!(&words[17..21], &[5 | (3 << 16), 0x1000, 0x1234, 1]);
        }
    }

    #[test]
    fn rdna_timestamps_leave_the_reserved_scope_bits_clear() {
        for protocol in [SdmaProtocol::Gfx10, SdmaProtocol::Gfx11] {
            for start in [None, Some(0x1_0000_3000)] {
                let mut words = [u32::MAX; 32];
                let length = SdmaCommand::Copy {
                    destination: 0x2000,
                    source: 0x1000,
                    size: 64,
                    options: GpuCopyOptions::default(),
                }
                .encode(
                    &mut words,
                    Some(TimingAddresses {
                        start,
                        end: 0x2_0000_4000,
                    }),
                    protocol,
                );
                let copy_offset = if start.is_some() { 8 } else { 5 };
                let end_offset = copy_offset + 7;
                assert_eq!(length, ((end_offset + 8) * 4) as u64);
                assert_eq!(words[0], 0x111);
                if start.is_some() {
                    assert_eq!(&words[5..8], &[0x20d, 0x3000, 1]);
                }
                assert_eq!(words[copy_offset], 1);
                assert_eq!(&words[end_offset..end_offset + 3], &[0x20d, 0x4000, 2]);
                assert_eq!(words[end_offset + 3], 0x111);
            }
        }
    }

    #[test]
    fn cdna_swap_keeps_the_legacy_layout_and_optional_timestamps() {
        for timing in [
            None,
            Some(TimingAddresses {
                start: None,
                end: 0x2_0000_4000,
            }),
            Some(TimingAddresses {
                start: Some(0x1_0000_3000),
                end: 0x2_0000_4000,
            }),
        ] {
            let mut words = [u32::MAX; 32];
            let length = SdmaCommand::Swap {
                address_a: 0x3_0000_1000,
                address_b: 0x4_0000_2000,
                size: 64,
                options: GpuCopyOptions::default(),
            }
            .encode(&mut words, timing, SdmaProtocol::Gfx9);
            let swap_offset = if timing.is_some_and(|value| value.start.is_some()) {
                assert_eq!(&words[..3], &[0x20d, 0x3000, 1]);
                3
            } else {
                0
            };
            assert_eq!(
                &words[swap_offset..swap_offset + 7],
                &[0x901, 63, 0, 0x1000, 3, 0x2000, 4]
            );
            let mut end = swap_offset + 7;
            if timing.is_some() {
                assert_eq!(&words[end..end + 3], &[0x20d, 0x4000, 2]);
                end += 3;
            }
            assert_eq!(length, (end * 4) as u64);
            assert!(words[end..].iter().all(|word| *word == 0));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod packet_contracts {
    use super::super::{
        GFX12_0_COPY_BYTES_PER_BATCH, GFX1250_CONTROLLED_COMMAND_BYTES, GpuCopySignal, GpuCopyWait,
        MAX_COMMAND_BYTES, MAX_INDIRECT_PACKET_BYTES,
    };
    use super::*;

    // Consume the wire stream in order, independently of the encoder's
    // offsets. The GFX12.5 checks follow the GFX125PLUS records in
    // api-headers/include/abce/sdma_packets.h. The provider implements HSA
    // atomic WRITE by GL2 exchange, which has its own opcode.
    struct Stream<'a>(&'a [u32]);

    impl Stream<'_> {
        fn word(&mut self) -> u32 {
            let value = self.0[0];
            self.0 = &self.0[1..];
            value
        }

        fn pair(&mut self) -> u64 {
            u64::from(self.word()) | (u64::from(self.word()) << 32)
        }

        fn gcr(&mut self, control: u32) {
            assert_eq!(&self.0[..6], &[0x111, 0, 0, control, 0, 0]);
            self.0 = &self.0[6..];
        }

        fn timestamp(&mut self, expected: u64) {
            assert_eq!(self.word(), 0x0300_020d);
            assert_eq!(self.pair(), expected);
        }
    }

    #[test]
    fn gfx1201_batch_covers_the_range_inside_one_cache_and_timing_envelope() {
        for (size, timed) in [
            (MAX_COPY_PACKET_BYTES + 1, false),
            (GFX12_0_COPY_BYTES_PER_BATCH, true),
        ] {
            let mut words = [u32::MAX; MAX_COMMAND_BYTES / 4];
            let source = 0x1_ffff_ffe0;
            let destination = 0x3_ffff_fff0;
            let bytes = SdmaCommand::Copy {
                source,
                destination,
                size: size.try_into().unwrap(),
                options: GpuCopyOptions::default(),
            }
            .encode(
                &mut words,
                timed.then_some(TimingAddresses {
                    start: Some(0x1000),
                    end: 0x1008,
                }),
                SdmaProtocol::Gfx12_0,
            );
            let mut stream = Stream(&words[..usize::try_from(bytes / 4).unwrap()]);
            assert_eq!(
                &stream.0[..5],
                &[SDMA_USER_GCR, 0, GCR_WRITEBACK | GCR_INVALIDATE, 0, 0]
            );
            stream.0 = &stream.0[5..];
            if timed {
                assert_eq!(stream.word(), 0x20d);
                assert_eq!(stream.pair(), 0x1000);
            }
            let mut copied = 0;
            while copied < size {
                let chunk = (size - copied).min(MAX_COPY_PACKET_BYTES);
                assert_eq!(stream.word(), SDMA_COPY_LINEAR);
                assert_eq!(u64::from(stream.word()) + 1, chunk);
                assert_eq!(stream.word(), 0);
                assert_eq!(stream.pair(), source + copied);
                assert_eq!(stream.pair(), destination + copied);
                copied += chunk;
            }
            if timed {
                assert_eq!(stream.word(), 0x20d);
                assert_eq!(stream.pair(), 0x1008);
            }
            assert_eq!(stream.0, &[SDMA_USER_GCR, 0, GCR_WRITEBACK, 0, 0]);
        }
    }

    const A: u64 = 0x1122_3344_5560;
    const B: u64 = 0x6655_4433_2200;

    fn check_transfer(
        swap: bool,
        options: GpuCopyOptions,
        size: u32,
        timing: Option<TimingAddresses>,
    ) {
        let command = if swap {
            SdmaCommand::Swap {
                address_a: A,
                address_b: B,
                size,
                options,
            }
        } else {
            SdmaCommand::Copy {
                source: A,
                destination: B,
                size,
                options,
            }
        };
        let mut words = [u32::MAX; GFX1250_CONTROLLED_COMMAND_BYTES / 4];
        let bytes = command.encode(&mut words, timing, SdmaProtocol::Gfx12_5);
        assert_eq!(bytes % 4, 0);
        let mut stream = Stream(&words[..usize::try_from(bytes / 4).unwrap()]);
        stream.gcr(0x4010);
        if let Some(start) = timing.and_then(|addresses| addresses.start) {
            stream.timestamp(start);
        }
        let header = stream.word();
        assert_eq!(header & 0xffff, if swap { 0x901 } else { 1 });
        assert_eq!(header & 0x2fcf_0000, 0);
        assert_eq!(header & (1 << 20) != 0, options.indirect_source);
        assert_eq!(header & (1 << 21) != 0, options.indirect_destination);
        let indirect = options.indirect_source || options.indirect_destination;
        let plain_copy = !swap && !indirect && options.wait.is_none() && options.signal.is_none();
        assert_eq!(header & (1 << 28) != 0, plain_copy);
        assert_eq!(header & (1 << 30) != 0, options.wait.is_some());
        assert_eq!(header & (1 << 31) != 0, options.signal.is_some());
        if let Some(wait) = options.wait {
            assert_eq!(stream.word(), 0x000c_0000 | u32::from(wait.function));
            assert_eq!(stream.pair(), wait.address);
            assert_eq!(stream.pair(), wait.reference);
            assert_eq!(stream.pair(), wait.mask);
        }
        assert_eq!(stream.word() + 1, size);
        assert_eq!(
            stream.word(),
            if indirect { 0x0c0c_0c00 } else { 0x0c0c_0000 }
        );
        assert_eq!(stream.pair(), A);
        assert_eq!(stream.pair(), B);
        if let Some(signal) = options.signal {
            let opcode = match signal.operation {
                GpuCopySignalOperation::Write => 0x67,
                GpuCopySignalOperation::Add => 0x6f,
                GpuCopySignalOperation::Subtract => 0x70,
            };
            assert_eq!(stream.word(), 0x000c_0000 | opcode);
            assert_eq!(stream.pair(), signal.address);
            assert_eq!(stream.pair(), signal.data);
        }
        if let Some(timing) = timing {
            stream.timestamp(timing.end);
        }
        stream.gcr(0x8010);
        assert!(stream.0.is_empty());
    }

    #[test]
    fn every_gfx1250_transfer_shape_decodes_within_the_published_length() {
        use GpuCopySignalOperation::{Add, Subtract, Write};
        let end = 0x7700_1234_5000;
        for timing in [
            None,
            Some(TimingAddresses { start: None, end }),
            Some(TimingAddresses {
                start: Some(0x8800_9876_5000),
                end,
            }),
        ] {
            for function in 0..=6 {
                for operation in [None, Some(Write), Some(Add), Some(Subtract)] {
                    for (swap, indirect_source, indirect_destination) in [
                        (true, false, false),
                        (false, false, false),
                        (false, false, true),
                        (false, true, false),
                        (false, true, true),
                    ] {
                        let options = GpuCopyOptions {
                            wait: (function != 0).then_some(GpuCopyWait {
                                address: 0x1234_5678_9000,
                                function,
                                reference: 0xf00d_babe_dead_beef,
                                mask: 0x8000_0000_ffff_00ff,
                            }),
                            signal: operation.map(|operation| GpuCopySignal {
                                address: 0x2222_3333_4400,
                                operation,
                                data: 0xcafe_0123_fedc_4567,
                            }),
                            indirect_source,
                            indirect_destination,
                        };
                        assert!(options.validate().is_ok());
                        let maximum = if indirect_source || indirect_destination {
                            MAX_INDIRECT_PACKET_BYTES
                        } else {
                            MAX_COPY_PACKET_BYTES
                        };
                        for size in [1, u32::try_from(maximum).unwrap()] {
                            check_transfer(swap, options, size, timing);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn control_slots_are_nonzero_aligned_and_use_a_defined_comparison() {
        for address in [0, 1, 4, 7, 8, u64::MAX - 7, u64::MAX] {
            let aligned = address != 0 && address % 8 == 0;
            let options = GpuCopyOptions {
                signal: Some(GpuCopySignal {
                    address,
                    operation: GpuCopySignalOperation::Write,
                    data: 0,
                }),
                ..GpuCopyOptions::default()
            };
            assert_eq!(options.validate().is_ok(), aligned);
            for function in u8::MIN..=u8::MAX {
                let options = GpuCopyOptions {
                    wait: Some(GpuCopyWait {
                        address,
                        function,
                        reference: 0,
                        mask: u64::MAX,
                    }),
                    ..GpuCopyOptions::default()
                };
                assert_eq!(
                    options.validate().is_ok(),
                    aligned && (1..=6).contains(&function)
                );
            }
        }
    }

    #[test]
    fn fill_and_fence_have_generation_specific_scope_and_lengths() {
        for (protocol, fence, fill, offset, bytes) in [
            (SdmaProtocol::Gfx9, 5, 0x8000_000b, 0, 20),
            (SdmaProtocol::Gfx10, 0x0003_0005, 0x8000_000b, 5, 60),
            (SdmaProtocol::Gfx11, 0x0003_0005, 0x8000_000b, 5, 60),
            (SdmaProtocol::Gfx12_0, 0x0013_0005, 0x8000_000b, 5, 60),
            (SdmaProtocol::Gfx12_5, 0x0313_0005, 0xa300_000b, 6, 68),
        ] {
            let mut words = [u32::MAX; 32];
            encode_fence(&mut words, A, protocol);
            assert_eq!(&words[..4], &[fence, 0x3344_5560, 0x1122, 1]);
            assert_eq!(words[4], u32::MAX);
            let command = SdmaCommand::Fill {
                destination: B,
                value: 0xfeed_beef,
                count: 13,
            };
            assert_eq!(command.encode(&mut words, None, protocol), bytes);
            assert_eq!(
                &words[offset..offset + 5],
                &[fill, 0x4433_2200, 0x6655, 0xfeed_beef, 48]
            );
            if matches!(protocol, SdmaProtocol::Gfx12_5) {
                Stream(&words).gcr(0x4010);
                Stream(&words[11..]).gcr(0x8010);
            }
        }
    }
}
