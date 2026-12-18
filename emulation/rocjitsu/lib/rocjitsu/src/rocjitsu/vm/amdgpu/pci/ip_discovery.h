// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file ip_discovery.h
/// @brief Builds the table a guest driver reads to learn what the GPU contains.
///
/// @details An AMD GPU does not tell the driver what it is through its PCI IDs.
/// The driver binds on the class code and then reads a table out of the device
/// that lists every IP block present, its version, and where its registers live.
/// Almost nothing else can happen first: the table is what decides which drivers
/// for which blocks are even instantiated.
///
/// So an emulated GPU has to publish one. Its contents are a design decision
/// rather than a transcription, because omitting a block is the cleanest way to
/// say "this device does not have one" and keeps the driver from initialising
/// something the model cannot answer.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocjitsu {

/// @brief How much of the table the driver will read, its DISCOVERY_TMR_SIZE.
///
/// @details Both paths that deliver a table are bounded by this: the device
/// stores only this much at the top of memory, and the driver refuses a larger
/// file outright ("ip discovery firmware too large"). It belongs to the format
/// rather than to either consumer, so both check against the same number.
constexpr std::size_t kDiscoveryTableBytes = 10 * 1024;

/// @brief Hardware identifiers, as the driver's tables spell them.
///
/// @details Values come from the driver's own soc15_hw_ip.h. Only the blocks a
/// generated table can currently describe are listed.
enum class IpHardwareId : uint16_t {
  Mp1 = 1,     ///< System management, which owns power and clocks.
  SmuIo = 4,   ///< System management I/O, including package identification.
  Gc = 11,     ///< Graphics and compute; its instance count is the XCC mask.
  MmHub = 34,  ///< Memory hub.
  AtHub = 35,  ///< Address translation hub.
  OssSys = 40, ///< Interrupt handling, among other system blocks.
  Hdp = 41,    ///< Host data path.
  Sdma0 = 42,  ///< System DMA.
  Nbif = 108,  ///< North bridge interface, the bus side of the device.
  Mp0 = 255    ///< Security processor, which the driver requires to be present.
};

/// @brief One IP block as the table describes it.
class IpBlock {
public:
  IpHardwareId hardware_id = IpHardwareId::Gc; ///< Which block this is.
  uint8_t instance = 0;                        ///< Which copy of it.
  uint8_t major = 0;                           ///< Version, as IP_VERSION spells it.
  uint8_t minor = 0;
  uint8_t revision = 0;
  std::vector<uint64_t> register_bases; ///< Where its registers start.

  [[nodiscard]] constexpr bool is(IpHardwareId id, uint8_t major_version, uint8_t minor_version,
                                  uint8_t rev) const {
    return hardware_id == id && major == major_version && minor == minor_version && revision == rev;
  }
};

/// The same IP revision selects register behavior and is published in discovery.
class IpBlockVersion {
public:
  IpHardwareId id;
  uint8_t major;
  uint8_t minor;
  uint8_t revision;

  bool operator==(const IpBlockVersion &) const = default;

  [[nodiscard]] constexpr bool matches(const IpBlock &block) const {
    return block.is(id, major, minor, revision);
  }

  [[nodiscard]] IpBlock instance(uint8_t index, std::vector<uint64_t> bases) const {
    return {id, index, major, minor, revision, std::move(bases)};
  }
};

/// @brief Compute topology consumed from the discovery binary's GC-info table.
///
/// @details These are the fields the stock driver copies into its graphics
/// configuration before GFX hardware initialization. They describe one
/// graphics instance: the discovery profile may publish several identical GC
/// block records while this table supplies the topology shared by each one.
struct GraphicsDiscoveryInfo {
  uint32_t shader_engines = 0;                 ///< Shader engines per graphics instance.
  uint32_t compute_units_per_shader_array = 0; ///< Compute units in one shader array.
  uint32_t shader_arrays_per_engine = 0;       ///< Shader arrays in one engine.
  uint32_t render_backends_per_engine = 0;     ///< Render backends in one engine.
  uint32_t texture_channel_caches = 0;         ///< Texture-channel caches in one instance.
  uint32_t wavefront_size = 0;                 ///< Lanes in one wavefront.
  uint32_t max_waves_per_simd = 0;             ///< Resident waves supported by one SIMD.
  uint32_t max_scratch_slots_per_cu = 0;       ///< Scratch waves addressable by one CU.
  uint32_t lds_size_kb = 0;                    ///< LDS capacity per CU, in KiB.
  uint32_t shader_complexes_per_engine = 0;    ///< Shader complexes in one engine.
  uint32_t packers_per_shader_complex = 0;     ///< Packers in one shader complex.
  uint32_t tcp_size_per_cu_kb = 0;             ///< GC-info v2.1 vector L1 size per CU in KiB.
  uint32_t tcc_size_kb = 0;                    ///< GC-info v2.1 L2 size per XCD in KiB.
};

/// @brief Everything a generated table describes.
class IpDiscoverySpec {
public:
  std::vector<IpBlock> blocks;    ///< The device's blocks, in any order.
  GraphicsDiscoveryInfo graphics; ///< Topology the driver consumes before GFX startup.
};

/// @brief The published blocks, looked up by what they are rather than scanned.
///
/// @details Built once, because the table does not change while a device is
/// alive. What it replaces was a linear scan of every record, run on each
/// lookup -- including once per interrupt-ring read, which is once per delivery
/// on a path that has a guest waiting at the end of it.
///
/// Records with no register bases are left out. A block the table names but
/// gives no registers is one the driver will instantiate and never address, so
/// there is nothing here to answer for it, and returning it would hand every
/// caller an empty segment list to guard against.
///
/// Holds pointers into the spec, so the spec must outlive the index and must
/// not have its block list resized afterwards.
class IpBlockIndex final {
public:
  /// @brief Index @p spec.
  /// @param[in] spec Blocks to index; must outlive this index.
  explicit IpBlockIndex(const IpDiscoverySpec &spec);

  /// @brief The record for one copy of one block.
  /// @param[in] id Which block.
  /// @param[in] instance Which copy of it.
  /// @returns The record, or nullptr when the table names no such copy or
  ///          gives it no registers.
  [[nodiscard]] const IpBlock *find(IpHardwareId id, uint8_t instance) const;

private:
  std::vector<const IpBlock *> blocks_;
};

/// @brief A serialized table, or the reason there is not one.
///
/// @details Building can fail, because the format's fields are narrower than
/// the spec's: a block count, a table size, or a base-address count that does
/// not fit would truncate into a table the driver misparses rather than
/// rejects. Saying so is better than emitting bytes that mean something else.
class IpDiscoveryBuild {
public:
  std::vector<std::byte> table; ///< The table, when it could be built.
  std::string problem;          ///< Why it could not be, when it could not.

  /// @returns Whether a table was produced.
  [[nodiscard]] bool ok() const { return problem.empty(); }
};

/// @brief Serialize @p spec into the binary the driver parses.
/// @param[in] spec The blocks to describe.
/// @returns The table, or why the spec cannot be expressed in the format.
[[nodiscard]] IpDiscoveryBuild build_ip_discovery_table(const IpDiscoverySpec &spec);

/// @brief Why a table would be rejected, if it would be.
///
/// @details Mirrors the checks the driver performs before it will read a table,
/// so a generated one can be validated here rather than by booting a guest and
/// reading a failure out of dmesg.
class IpDiscoveryValidation {
public:
  bool valid = false;  ///< Whether the driver would accept the table.
  std::string problem; ///< What is wrong with it, when it would not.
};

/// @brief Check that the driver would accept a table *and use every record in it*.
///
/// @details Covers what `amdgpu_discovery_init` verifies before it will use a
/// table — signatures and checksums for the binary, the block list, and the
/// harvest table — and then walks the structures the way
/// `amdgpu_discovery_reg_base_init` walks them. That second half is the part
/// that matters: a table can satisfy every checksum and still describe a device
/// the driver refuses, and it refuses with a bare `-EINVAL` and no diagnostic.
/// A die pointed at the wrong place, a block count that disagrees with the
/// records behind it, and a missing graphics block all fail that way.
///
/// It is deliberately stricter than the driver in one direction: records the
/// driver would silently *drop* rather than refuse — an instance or hardware id
/// past the range it keeps — are reported here as problems. A table full of
/// dropped records parses into a guest quietly missing blocks, which is worse
/// to debug than a refusal. So a rejection means "the driver would not use this
/// table as written", not always "the driver would fail to parse it". Callers
/// that gate device construction on this are choosing that stricter contract.
///
/// Every read is bounds-checked against @p table rather than trusting the
/// lengths written inside it, because the input may be arbitrary bytes.
///
/// @param[in] table The serialized table.
/// @returns Whether the driver would accept it, and why not if it would not.
[[nodiscard]] IpDiscoveryValidation validate_ip_discovery_table(std::span<const std::byte> table);

} // namespace rocjitsu
