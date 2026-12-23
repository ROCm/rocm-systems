// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx9/atom_bios.h"

#include "rocjitsu/vm/amdgpu/pci/firmware_bytes.h"

#include <string_view>

namespace rocjitsu {

std::vector<std::byte> atom_image(const AtomBoardInfo &board) {
  // The direct-load driver has no PSP to report ECC support. Even though
  // VBIOS is optional for passthrough, the RAS query needs an ATOM context.
  // A posted device supplies a data-only shadow at the start of VRAM.
  constexpr uint16_t rom = 0x100;
  constexpr uint16_t commands = 0x140;
  // Table sizes follow the packed structures in Linux atomfirmware.h.
  constexpr uint16_t command_bytes = 4 + 81 * sizeof(uint16_t);
  constexpr uint16_t data_bytes = 4 + 35 * sizeof(uint16_t);
  constexpr uint16_t firmware_size = 72;
  constexpr uint16_t smu_bytes = 28;
  constexpr uint16_t data = commands + command_bytes;
  constexpr uint16_t firmware = data + data_bytes;
  constexpr uint16_t smu = firmware + firmware_size;
  constexpr uint16_t umc = smu + smu_bytes;
  std::vector<std::byte> image(1024);
  put_firmware_u16(image, 0, 0xaa55);
  image[2] = std::byte{2};
  const auto text = [&](uint16_t at, std::string_view value) {
    for (const char character : value) {
      image[at++] = static_cast<std::byte>(character);
    }
  };
  text(0x30, " 761295520");
  text(0x50, "01/01/00"); // Fixed date for the synthetic image.
  text(0x80, board.name);
  put_firmware_u16(image, 0x48, rom);
  const auto header = [&](uint16_t at, uint16_t bytes, uint8_t major, uint8_t minor) {
    put_firmware_u16(image, at, bytes);
    image[at + 2] = static_cast<std::byte>(major);
    image[at + 3] = static_cast<std::byte>(minor);
  };
  // atom_rom_header_v2_2 and atom_master_list_of_data_tables_v2_1.
  header(rom, 40, 2, 2);
  text(rom + 4, "ATOM");
  put_firmware_u16(image, rom + 0x0c, 0x90);
  text(0x90, "rocjitsu");
  put_firmware_u16(image, rom + 0x1e, commands);
  put_firmware_u16(image, rom + 0x20, data);
  header(commands, command_bytes, 2, 1);
  header(data, data_bytes, 2, 1);
  put_firmware_u16(image, data + 4 + 2 * 4, firmware);
  put_firmware_u16(image, data + 4 + 2 * 8, smu);
  put_firmware_u16(image, data + 4 + 2 * 24, umc);
  // atom_firmware_info_v3_1, atom_smu_info_v3_1 and atom_umc_info_v3_1.
  // Clock fields are in units of 10 kHz. No memory or SRAM ECC is present.
  header(firmware, firmware_size, 3, 1);
  put_firmware_u32(image, firmware + 8, board.engine_clock);
  put_firmware_u32(image, firmware + 12, board.memory_clock);
  put_firmware_u32(image, firmware + 24, kBiosScratchBase);
  header(smu, smu_bytes, 3, 1);
  put_firmware_u32(image, smu + 16, 10000);
  header(umc, 32, 3, 1);
  put_firmware_u32(image, umc + 28, 10000);
  image.back() = static_cast<std::byte>(-firmware_byte_sum(image) & 0xff);
  return image;
}

} // namespace rocjitsu
