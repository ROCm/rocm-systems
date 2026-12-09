// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rj_waitcheck_smoke_test.cpp
/// @brief End-to-end smoke test for the rj_waitcheck command-line tool.

#include "waitcheck_fixture.h"

#include <gtest/gtest.h>
#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

std::filesystem::path g_waitcheck_tool;

struct TempDir {
  std::filesystem::path path;

  explicit TempDir(std::filesystem::path temp_path) : path(std::move(temp_path)) {
    std::filesystem::create_directories(path);
  }

  ~TempDir() { std::filesystem::remove_all(path); }
};

std::string shell_quote(std::string_view text) {
  std::string quoted = "'";
  for (const char ch : text) {
    if (ch == '\'') {
      quoted += "'\\''";
    } else {
      quoted += ch;
    }
  }
  quoted += "'";
  return quoted;
}

std::string read_text_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

// Debug builds trace fat-binary unpacking. Keep other stderr output (including
// sanitizer reports) visible as a test failure.
bool has_only_debug_logs(std::string_view text) {
  while (!text.empty()) {
    const size_t end = text.find('\n');
    if (!text.substr(0, end).starts_with("[rj debug] ")) {
      return false;
    }
    if (end == std::string_view::npos) {
      break;
    }
    text.remove_prefix(end + 1);
  }
  return true;
}

bool command_exited_with(int status, int code) {
  return status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == code;
}

bool command_succeeded(int status) { return command_exited_with(status, 0); }

bool write_binary_file(const std::filesystem::path &path, const std::vector<uint8_t> &contents) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(contents.data()),
            static_cast<std::streamsize>(contents.size()));
  return out.good();
}

std::vector<uint8_t> read_binary_file(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

template <typename T> void append_value(std::vector<uint8_t> &bytes, T value) {
  const auto *raw = reinterpret_cast<const uint8_t *>(&value);
  bytes.insert(bytes.end(), raw, raw + sizeof(value));
}

std::vector<uint8_t> make_clang_offload_bundle(const std::vector<uint8_t> &code_object,
                                               bool include_spirv = false) {
  constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
  constexpr std::string_view host_id = "host-x86_64-unknown-linux-gnu-";
  constexpr std::string_view gpu_id = "hipv4-amdgcn-amd-amdhsa--gfx950";
  constexpr std::string_view spirv_id = "hip-spirv64-amd-amdhsa--amdgcnspirv";
  constexpr std::array<uint8_t, 20> spirv{0x03, 0x02, 0x23, 0x07, 0x00, 0x06, 0x01,
                                          0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
                                          0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  const uint64_t bundle_count = include_spirv ? 3 : 2;
  const uint64_t header_size = magic.size() + sizeof(bundle_count) +
                               bundle_count * 3 * sizeof(uint64_t) + host_id.size() +
                               gpu_id.size() + (include_spirv ? spirv_id.size() : 0);
  const uint64_t payload_offset = rocjitsu::waitcheck_test::align_up(header_size, 4096);

  std::vector<uint8_t> bundle;
  bundle.insert(bundle.end(), magic.begin(), magic.end());
  append_value(bundle, bundle_count);
  append_value(bundle, payload_offset);
  append_value(bundle, uint64_t{0});
  append_value(bundle, static_cast<uint64_t>(host_id.size()));
  bundle.insert(bundle.end(), host_id.begin(), host_id.end());
  append_value(bundle, payload_offset);
  append_value(bundle, static_cast<uint64_t>(code_object.size()));
  append_value(bundle, static_cast<uint64_t>(gpu_id.size()));
  bundle.insert(bundle.end(), gpu_id.begin(), gpu_id.end());
  if (include_spirv) {
    append_value(bundle, payload_offset + code_object.size());
    append_value(bundle, static_cast<uint64_t>(spirv.size()));
    append_value(bundle, static_cast<uint64_t>(spirv_id.size()));
    bundle.insert(bundle.end(), spirv_id.begin(), spirv_id.end());
  }
  bundle.resize(static_cast<size_t>(payload_offset), 0);
  bundle.insert(bundle.end(), code_object.begin(), code_object.end());
  if (include_spirv) {
    bundle.insert(bundle.end(), spirv.begin(), spirv.end());
  }
  return bundle;
}

std::vector<uint8_t> make_compressed_offload_bundle(const std::vector<uint8_t> &bundle,
                                                    uint16_t version, bool use_zstd) {
  constexpr std::string_view magic = "CCOB";
  constexpr uint64_t hash = 0;
  const size_t header_size = version == 1 ? 20 : version == 2 ? 24 : 32;
  std::vector<uint8_t> compressed;
  if (use_zstd) {
    compressed.resize(ZSTD_compressBound(bundle.size()));
    const auto size = ZSTD_compress(compressed.data(), compressed.size(), bundle.data(),
                                    bundle.size(), ZSTD_CLEVEL_DEFAULT);
    if (ZSTD_isError(size)) {
      return {};
    }
    compressed.resize(size);
  } else {
    auto size = compressBound(bundle.size());
    compressed.resize(size);
    if (compress2(compressed.data(), &size, bundle.data(), bundle.size(), Z_NO_COMPRESSION) !=
        Z_OK) {
      return {};
    }
    compressed.resize(size);
  }
  std::vector<uint8_t> result(magic.begin(), magic.end());
  append_value(result, version);
  append_value(result, static_cast<uint16_t>(use_zstd));
  if (version == 3) {
    append_value(result, static_cast<uint64_t>(header_size + compressed.size()));
    append_value(result, static_cast<uint64_t>(bundle.size()));
  } else {
    if (version == 2) {
      append_value(result, static_cast<uint32_t>(header_size + compressed.size()));
    }
    append_value(result, static_cast<uint32_t>(bundle.size()));
  }
  append_value(result, hash);
  result.insert(result.end(), compressed.begin(), compressed.end());
  return result;
}

std::vector<uint8_t>
make_gnu_host_fat_binary(const std::vector<std::vector<uint8_t>> &compressed_bundles) {
  std::vector<uint8_t> fatbin;
  for (const auto &bundle : compressed_bundles) {
    fatbin.resize(static_cast<size_t>(rocjitsu::waitcheck_test::align_up(fatbin.size(), 4096)), 0);
    fatbin.insert(fatbin.end(), bundle.begin(), bundle.end());
  }

  constexpr uint64_t fatbin_offset = 0x100;
  std::vector<uint8_t> shstrtab{'\0'};
  const uint32_t fatbin_name = rocjitsu::waitcheck_test::add_elf_name(shstrtab, ".hip_fatbin");
  const uint32_t shstrtab_name = rocjitsu::waitcheck_test::add_elf_name(shstrtab, ".shstrtab");
  const uint64_t shstrtab_offset = fatbin_offset + fatbin.size();
  const uint64_t shoff = rocjitsu::waitcheck_test::align_up(shstrtab_offset + shstrtab.size(), 8);
  constexpr uint16_t section_count = 3;
  std::vector<uint8_t> image(shoff + section_count * sizeof(rocjitsu::Elf64_Shdr), 0);

  rocjitsu::Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, rocjitsu::EI_MAGIC, rocjitsu::EI_MAGIC_SIZE);
  ehdr.e_ident[rocjitsu::EI_CLASS] = rocjitsu::ELFCLASS64;
  ehdr.e_ident[rocjitsu::EI_DATA] = 1;
  ehdr.e_ident[rocjitsu::EI_VERSION] = 1;
  ehdr.e_ident[rocjitsu::EI_OSABI] = rocjitsu::ELFOSABI_GNU;
  ehdr.e_type = rocjitsu::ET_DYN;
  ehdr.e_machine = rocjitsu::EM_X86_64;
  ehdr.e_version = 1;
  ehdr.e_ehsize = sizeof(rocjitsu::Elf64_Ehdr);
  ehdr.e_shoff = shoff;
  ehdr.e_shentsize = sizeof(rocjitsu::Elf64_Shdr);
  ehdr.e_shnum = section_count;
  ehdr.e_shstrndx = 2;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));
  std::memcpy(image.data() + fatbin_offset, fatbin.data(), fatbin.size());
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());

  std::array<rocjitsu::Elf64_Shdr, section_count> shdrs{};
  shdrs[1].sh_name = fatbin_name;
  shdrs[1].sh_type = rocjitsu::SHT_PROGBITS;
  shdrs[1].sh_offset = fatbin_offset;
  shdrs[1].sh_size = fatbin.size();
  shdrs[1].sh_addralign = 4096;
  shdrs[2].sh_name = shstrtab_name;
  shdrs[2].sh_type = rocjitsu::SHT_STRTAB;
  shdrs[2].sh_offset = shstrtab_offset;
  shdrs[2].sh_size = shstrtab.size();
  shdrs[2].sh_addralign = 1;
  std::memcpy(image.data() + shoff, shdrs.data(), shdrs.size() * sizeof(rocjitsu::Elf64_Shdr));
  return image;
}

} // namespace

TEST(RjWaitcheck, ReportsMissingWait) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "missing_wait_gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx1200 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_exited_with(status, 4)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 4> expected = {"rj_waitcheck:", "diagnostics=1",
                                                    "missing s_wait_loadcnt 0", "consumer .text+"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, ListsAndScansConcatenatedCompressedGfx950Bundles) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "pytorch_style_gfx950.so";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto missing = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto correct = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto hazard_bundle = make_clang_offload_bundle(missing);
  // With uncompressed zlib blocks these bytes also appear in the compressed payload.
  hazard_bundle.insert(hazard_bundle.end(), {'C', 'C', 'O', 'B'});
  for (uint16_t version : {1, 2, 3}) {
    for (bool use_zstd : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "version=" << version << " zstd=" << use_zstd);
      const auto executable = make_gnu_host_fat_binary(
          {make_compressed_offload_bundle(hazard_bundle, version, use_zstd),
           make_compressed_offload_bundle(make_clang_offload_bundle(correct), version, use_zstd)});
      ASSERT_TRUE(write_binary_file(input, executable));

      std::string command = shell_quote(g_waitcheck_tool.string()) + " --list-code-objects " +
                            shell_quote(input.string()) + " > " + shell_quote(output.string()) +
                            " 2> " + shell_quote(error.string());
      int status = std::system(command.c_str());
      std::string stdout_text = read_text_file(output);
      std::string stderr_text = read_text_file(error);
      ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                             << stderr_text << "\nstdout:\n"
                                             << stdout_text;
      EXPECT_TRUE(has_only_debug_logs(stderr_text)) << stderr_text;
      EXPECT_TRUE(contains(stdout_text, "gfx950: 2")) << stdout_text;

      command = shell_quote(g_waitcheck_tool.string()) + " --all-code-objects --no-fail " +
                shell_quote(input.string()) + " > " + shell_quote(output.string()) + " 2> " +
                shell_quote(error.string());
      status = std::system(command.c_str());
      stdout_text = read_text_file(output);
      stderr_text = read_text_file(error);
      ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                             << stderr_text << "\nstdout:\n"
                                             << stdout_text;
      EXPECT_TRUE(has_only_debug_logs(stderr_text)) << stderr_text;
      EXPECT_TRUE(contains(stdout_text, "missing s_waitcnt vmcnt(0)")) << stdout_text;
      EXPECT_TRUE(contains(stdout_text,
                           "rj_waitcheck: scanned inputs=1 skipped=0 code-objects=2 diagnostics=1"))
          << stdout_text;

      const auto bulk_dir = temp_dir.path / "bulk";
      command = shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
                " --target gfx950 --extract-code-objects " + shell_quote(bulk_dir.string()) +
                " > " + shell_quote(output.string()) + " 2> " + shell_quote(error.string());
      status = std::system(command.c_str());
      stdout_text = read_text_file(output);
      stderr_text = read_text_file(error);
      ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                             << stderr_text << "\nstdout:\n"
                                             << stdout_text;
      EXPECT_EQ(std::count(stdout_text.begin(), stdout_text.end(), '\n'), 2);
      EXPECT_TRUE(contains(stdout_text, "\"code_object_index\":0")) << stdout_text;
      EXPECT_TRUE(contains(stdout_text, "\"code_object_index\":1")) << stdout_text;
      EXPECT_EQ(read_binary_file(bulk_dir / "gfx950-0000.hsaco"), missing);
      EXPECT_EQ(read_binary_file(bulk_dir / "gfx950-0001.hsaco"), correct);
    }
  }
}

TEST(RjWaitcheck, BulkExtractionRejectsInputAliasAndDifferentExistingOutput) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "input.co";
  const auto bulk_dir = temp_dir.path / "bulk";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  ASSERT_TRUE(write_binary_file(input, image));
  std::filesystem::create_directories(bulk_dir);
  const auto extracted = bulk_dir / "gfx1200-0000.hsaco";
  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --target gfx1200 "
                              "--extract-code-objects " +
                              shell_quote(bulk_dir.string()) + " > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  std::filesystem::create_symlink(input, extracted);
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "aliases input")) << read_text_file(error);
  EXPECT_EQ(read_binary_file(input), image);

  std::filesystem::remove(extracted);
  ASSERT_TRUE(write_binary_file(extracted, {1, 2, 3, 4}));
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "different bytes")) << read_text_file(error);
  EXPECT_EQ(read_binary_file(extracted), (std::vector<uint8_t>{1, 2, 3, 4}));
  EXPECT_EQ(read_binary_file(input), image);

  const auto other = temp_dir.path / "same-bytes.co";
  ASSERT_TRUE(write_binary_file(other, image));
  std::filesystem::remove(extracted);
  std::filesystem::create_symlink(other, extracted);
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "symlink")) << read_text_file(error);
  EXPECT_EQ(read_binary_file(other), image);
}

TEST(RjWaitcheck, ListsCodeObjectsAndKernelsAsJsonl) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  std::filesystem::create_directory(corpus);
  const auto input = corpus / "inventory_gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", {0xBF810000u}}, {"second", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  ASSERT_TRUE(write_binary_file(corpus / "unrelated.txt", {'t', 'e', 'x', 't'}));
  const std::string command = shell_quote(g_waitcheck_tool.string()) +
                              " --recursive --list-kernels --skip-unsupported " +
                              shell_quote(corpus.string()) + " > " + shell_quote(output.string()) +
                              " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  const std::string parse = "python3 -c 'import json, sys; list(map(json.loads, sys.stdin))' < " +
                            shell_quote(output.string());
  EXPECT_TRUE(command_succeeded(std::system(parse.c_str()))) << stdout_text;
  EXPECT_EQ(std::count(stdout_text.begin(), stdout_text.end(), '\n'), 3);
  EXPECT_TRUE(contains(stdout_text, "\"schema\":\"rj-waitcheck-corpus-inventory-v1\""))
      << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kind\":\"code-object\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"target\":\"gfx950\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_count\":2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_name\":\"first\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_entry_hex\":\"0x0\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_name\":\"second\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "\"kernel_entry_hex\":\"0x4\"")) << stdout_text;
}

TEST(RjWaitcheck, KernelEntryChecksOnlySelectedDescriptor) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "multi_kernel_gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u}},
       {"clean", {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  // The second descriptor starts after the first kernel's three encoded
  // words. A whole-object check reports the first kernel's hazard; selecting
  // entry 0xc must decode and analyze only the clean second kernel.
  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --target gfx950 --kernel-entry 0xc > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "gfx950[0]:kernel=.text+0xc")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "instructions=3 memory-events=1 diagnostics=0")) << stdout_text;
}

TEST(RjWaitcheck, FunctionEntryWaveSizeDoesNotInventRegisterAllocation) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "function-only-gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx1200_function_only_padded_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --target gfx1200 --kernel-entry 0x10 --wave-size 32 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2)) << read_text_file(error);
  EXPECT_TRUE(contains(read_text_file(error), "descriptorless code has no VGPR allocation"))
      << read_text_file(error);
}

struct WaitcheckOutput {
  std::string out;
  std::string err;
};

WaitcheckOutput run_waitcheck(const std::filesystem::path &input, const std::string &flags,
                              int expected_status) {
  const auto output = input.parent_path() / "stdout.txt";
  const auto error = input.parent_path() / "stderr.txt";
  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " " + flags + " > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  WaitcheckOutput result{read_text_file(output), read_text_file(error)};
  EXPECT_TRUE(command_exited_with(status, expected_status)) << command << "\n"
                                                            << result.out << result.err;
  return result;
}

TEST(RjWaitcheck, ExplicitDescriptorlessHazardsAreProvisional) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "descriptorless.co";
  const auto diagnostics = dir.path / "hazards.jsonl";
  // s_load_dword s4, s[0:1], 0 / s_mov_b32 s5, s4 / s_endpgm
  std::vector<uint32_t> code{0xC0020100U, 0U, 0xBE850004U, 0xBF810000U};
  constexpr auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(code, target)));
  const std::string selection = "--kernel-entry 0 --wave-size 64";
  const auto hazard = run_waitcheck(input, selection, 2);
  EXPECT_TRUE(contains(hazard.out, "provisional: missing s_waitcnt lgkmcnt(0)")) << hazard.out;
  EXPECT_TRUE(contains(hazard.err, "descriptorless code has no VGPR allocation")) << hazard.err;
  const auto counts = run_waitcheck(input, selection + " --max-diagnostics 0 --no-fail", 2);
  EXPECT_TRUE(contains(counts.out, "provisional hazards=1")) << counts.out;
  EXPECT_FALSE(contains(counts.out, "missing s_waitcnt")) << counts.out;

  const auto sweep = run_waitcheck(
      input,
      "--exhaustive --target gfx950 --diagnostics-jsonl " + shell_quote(diagnostics.string()), 2);
  EXPECT_TRUE(contains(sweep.out, "diagnostics=0 analysis-errors=1")) << sweep.out;
  EXPECT_TRUE(read_text_file(diagnostics).empty());

  code.insert(code.begin() + 2, 0xBF8CC07FU); // s_waitcnt lgkmcnt(0)
  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(code, target)));
  const auto clean = run_waitcheck(input, selection, 2);
  EXPECT_FALSE(contains(clean.out, "provisional")) << clean.out;
  EXPECT_TRUE(contains(clean.err, "descriptorless code has no VGPR allocation")) << clean.err;
}

TEST(RjWaitcheck, PrintedDiagnosticIdentifiesHazardousKernel) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "two-kernels-gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}}, {"clean", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --all-code-objects --no-fail > " +
                              shell_quote(output.string());
  ASSERT_TRUE(command_succeeded(std::system(command.c_str())));
  const std::string report = read_text_file(output);
  EXPECT_TRUE(contains(report, ":kernel=hazard@.text+0x0:.text+")) << report;
  EXPECT_FALSE(contains(report, ":kernel=clean@")) << report;
}

TEST(RjWaitcheck, ListingRetainsDescriptorsSharingEntryAndWave) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "alias-descriptors-gfx1200.co";
  const auto output = temp_dir.path / "inventory.jsonl";
  const std::vector<uint32_t> program{0xBFB00000U};
  auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", program}, {"alias", program}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const uint64_t second_descriptor = 0x100 + 2 * program.size() * sizeof(uint32_t) + 64;
  const int64_t shared_entry =
      -static_cast<int64_t>(2 * program.size() * sizeof(uint32_t) + 0x1000 + 64);
  std::memcpy(image.data() + second_descriptor + 16, &shared_entry, sizeof(shared_entry));
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx1200 --list-kernels > " +
                              shell_quote(output.string());
  ASSERT_TRUE(command_succeeded(std::system(command.c_str())));
  const std::string jsonl = read_text_file(output);
  EXPECT_TRUE(contains(jsonl, "\"kernel_count\":2")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_count\":1")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"kernel_name\":\"first\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"kernel_name\":\"alias\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_name\":\"first\"")) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"analysis_group_descriptor_vaddrs\":[")) << jsonl;

  const auto summary = temp_dir.path / "summary.txt";
  const std::string exhaustive =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx1200 --summary-only --no-fail > " + shell_quote(summary.string());
  ASSERT_TRUE(command_succeeded(std::system(exhaustive.c_str())));
  EXPECT_TRUE(contains(read_text_file(summary), "kernels=1/1"));
}

TEST(RjWaitcheck, ExhaustiveSchedulesKernelsAndReportsSlowest) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "multi_kernel_gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u}},
       {"clean", {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx950 --summary-only --no-fail --progress -j2 "
      "--slowest-kernels 2 > " +
      shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(contains(stderr_text, "active=")) << stderr_text;
  EXPECT_TRUE(contains(stderr_text, "100% kernels 2/2 code-objects 1/1")) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "code-objects=1/1 kernels=2/2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "rj_waitcheck: slowest-kernels count=2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "name=\"hazard\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "name=\"clean\"")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "entry=0x0")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "entry=0xc")) << stdout_text;
}

TEST(RjWaitcheck, FastSweepReportsTimingsOnlyForCompletedKernels) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "timed.co";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"clean", {0xBF810000U}}, {"hazard", {0xE0501000U, 0x80000008U, 0x7E020300U, 0xBF810000U}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const std::string options = "--all-code-objects --skip-unsupported --max-diagnostics 0 "
                              "--summary-only --slowest-kernels 2";
  const auto full = run_waitcheck(input, options, 4);
  EXPECT_TRUE(contains(full.out, "slowest-kernels count=2")) << full.out;
  const auto fast = run_waitcheck(input, options + " --stop-after-first-diagnostic", 4);
  EXPECT_TRUE(contains(fast.out, "slowest-kernels count=1")) << fast.out;
  EXPECT_TRUE(contains(fast.out, "name=\"clean\"")) << fast.out;
  EXPECT_FALSE(contains(fast.out, "name=\"hazard\"")) << fast.out;
}

TEST(RjWaitcheck, ExhaustiveWritesLosslessPerKernelDiagnosticJsonl) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "multi_kernel_gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  constexpr uint32_t endpgm = 0xBF810000u;
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first_hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, endpgm}},
       {"second_hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, endpgm}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx950 --summary-only --no-fail -j2 --diagnostics-jsonl " +
      shell_quote(diagnostics.string()) + " > " + shell_quote(output.string()) + " 2> " +
      shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);
  const std::string diagnostic_text = read_text_file(diagnostics);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "code-objects=1/1 kernels=2/2")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=2 analysis-errors=0")) << stdout_text;
  EXPECT_EQ(std::count(diagnostic_text.begin(), diagnostic_text.end(), '\n'), 2);
  EXPECT_TRUE(contains(diagnostic_text, "\"schema\":\"rj-waitcheck-diagnostic-v1\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"target\":\"gfx950\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"code_object_index\":0")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"first_hazard\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_entry_hex\":\"0x0\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"second_hazard\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_entry_hex\":\"0x10\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"access\":\"use\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"register\":{\"class\":\"vgpr\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"producer_instruction\":")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_argv\":[")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_command\":")) << diagnostic_text;
  EXPECT_FALSE(contains(diagnostic_text, "--max-cfg-event-mib")) << diagnostic_text;

  const std::string visible_command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx950 --no-fail --diagnostics-jsonl " +
      shell_quote(diagnostics.string()) + " > " + shell_quote(output.string());
  EXPECT_TRUE(command_succeeded(std::system(visible_command.c_str())));
  EXPECT_TRUE(contains(read_text_file(output), "diagnostics=2"));
  EXPECT_FALSE(contains(read_text_file(output), "omitted"));
}

TEST(RjWaitcheck, CfgEventBudgetAppliesToSweepsAndRecovery) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "joins.co";
  // Each CFG join retains another possible load until the final wait.
  std::vector<uint32_t> code;
  for (uint32_t i = 0; i < 64; ++i) {
    code.insert(code.end(), {0xbf068004 + 256 * i, 0xbf840002, // skip unless s4 == i
                             0xdc508000 + 4 * i, 0x08000000}); // global_load_dword v8
  }
  code.insert(code.end(), {0xbf8c0f70, 0x7e0e0308, 0xbf810000}); // wait, read v8, end
  ASSERT_TRUE(write_binary_file(input, rocjitsu::waitcheck_test::make_gfx_code_object(
                                           code, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX942)));
  const std::string flags = "--exhaustive --target gfx942 --summary-only";
  const auto limited = run_waitcheck(input, flags + " --max-cfg-event-mib 1", 2);
  EXPECT_TRUE(contains(limited.err, "CFG pending-event storage exceeded 1048576 bytes"))
      << limited.err;
  EXPECT_TRUE(contains(limited.out, "kernels=0/1")) << limited.out;
  const auto raised = run_waitcheck(input, flags + " --max-cfg-event-mib 1024", 0);
  EXPECT_TRUE(contains(raised.out, "kernels=1/1")) << raised.out;
  EXPECT_EQ(raised.out, run_waitcheck(input, flags, 0).out);

  for (const std::string value : {"0", "-1", "1.5", "17592186044416"}) {
    // 2^44 MiB overflows even a 64-bit size_t when converted to bytes.
    run_waitcheck(input, "--max-cfg-event-mib=" + value, 1);
  }
}

TEST(RjWaitcheck, TrapAbortOptionPreservesIndependentKernelsAndReproducers) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "trap.co";
  const auto output = temp_dir.path / "output.txt";
  const auto hazards = temp_dir.path / "hazards.jsonl";
  const auto parity = temp_dir.path / "parity.jsonl";
  constexpr uint32_t endpgm = 0xbf810000u;
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"stub", {0xbf920002u}},
       {"hazard", {0xe0501000u, 0x80000008u, 0x7e020300u, endpgm}},
       {"strong_wait",
        {0xe0501000u, 0x80000008u, 0xe05d1000u, 0x80100008u, 0xbf8c0f70u, 0x7e020300u, endpgm}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const auto run = [&](std::string flags) {
    const std::string command = shell_quote(g_waitcheck_tool.string()) +
                                " --target gfx950 --no-fail " + flags + " " +
                                shell_quote(input.string()) + " > " + shell_quote(output.string());
    return std::system(command.c_str());
  };
  ASSERT_TRUE(command_succeeded(run("--kernel-entry 0")));
  EXPECT_TRUE(contains(read_text_file(output), "diagnostics=1"));
  ASSERT_TRUE(command_succeeded(run("--kernel-entry 0 --assume-trap-two-aborts")));
  EXPECT_TRUE(contains(read_text_file(output), "instructions=1 memory-events=0 diagnostics=0"));
  EXPECT_TRUE(contains(read_text_file(output), "trap-two=abort"));

  ASSERT_TRUE(command_succeeded(run(
      "--exhaustive --assume-trap-two-aborts --max-cfg-event-mib 1024 --diagnostics-jsonl " +
      shell_quote(hazards.string()) + " --counter-parity-jsonl " + shell_quote(parity.string()))));
  EXPECT_TRUE(contains(read_text_file(output), "kernels=3/3"));
  EXPECT_TRUE(contains(read_text_file(hazards), "\"kernel_name\":\"hazard\""));
  for (const auto &path : {hazards, parity}) {
    const auto text = read_text_file(path);
    EXPECT_EQ(std::ranges::count(text, '\n'), 1);
    EXPECT_TRUE(contains(text, "\"--assume-trap-two-aborts\""));
    EXPECT_TRUE(contains(text, "'--assume-trap-two-aborts'"));
    EXPECT_TRUE(contains(text, "\"--max-cfg-event-mib\",\"1024\"")) << text;
    EXPECT_TRUE(contains(text, "'--max-cfg-event-mib' '1024'")) << text;
  }
}

TEST(RjWaitcheck, IncompleteKernelDoesNotEmitDiagnosticJsonl) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "control_transfer_gfx1201.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(
      {rocjitsu::waitcheck_test::v_add_f32_e32_word(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0),
       rocjitsu::waitcheck_test::s_mov_b32_word(/*sdst=*/2, /*ssrc0=*/128),
       rocjitsu::waitcheck_test::s_setpc_b64_word(/*ssrc0=*/8)});
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --exhaustive --target gfx1201 --summary-only --no-fail "
                              "--diagnostics-jsonl " +
                              shell_quote(diagnostics.string()) + " > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);
  const std::string diagnostic_text = read_text_file(diagnostics);

  ASSERT_TRUE(command_exited_with(status, 2)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(contains(stderr_text, "incomplete control flow")) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=0 analysis-errors=1")) << stdout_text;
  EXPECT_TRUE(diagnostic_text.empty()) << diagnostic_text;
}

TEST(RjWaitcheck, CompletedKernelHazardSurvivesIncompleteObjectSkip) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "mixed-gfx1201.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  const auto parity = temp_dir.path / "parity.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U, 0xBFB00000U}},
       {"incomplete",
        {rocjitsu::waitcheck_test::v_add_f32_e32_word(0, 2, 0),
         rocjitsu::waitcheck_test::s_mov_b32_word(2, 128),
         rocjitsu::waitcheck_test::s_setpc_b64_word(8)}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  const auto run = [&](const std::string &flags, int expected_status) {
    const std::string command = shell_quote(g_waitcheck_tool.string()) + " --skip-unsupported " +
                                flags + " " + shell_quote(input.string()) + " > " +
                                shell_quote(output.string());
    EXPECT_TRUE(command_exited_with(std::system(command.c_str()), expected_status)) << flags;
    return read_text_file(output);
  };
  for (const std::string mode : {"--target gfx1201 --code-object-index 0", "--all-code-objects"}) {
    const std::string text = run(mode, 4);
    EXPECT_TRUE(contains(text, ":kernel=hazard@")) << text;
    EXPECT_TRUE(contains(text, "skipped=1 code-objects=0 diagnostics=>=1")) << text;
  }
  // The failed second entry and an absent wave32 group at the first entry
  // must not recover a hazard from the unselected wave64 group.
  for (const std::string selection : {"--kernel-entry 0x14", "--kernel-entry 0 --wave-size 32"}) {
    const std::string text = run(selection, 0);
    EXPECT_TRUE(contains(text, "skipped=1 code-objects=0 diagnostics=0")) << text;
    EXPECT_FALSE(contains(text, ":kernel=hazard@")) << text;
  }

  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --all-code-objects --skip-unsupported --diagnostics-jsonl " +
      shell_quote(diagnostics.string()) + " > " + shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 4)) << read_text_file(output);
  const std::string summary = read_text_file(output);
  EXPECT_TRUE(contains(summary, "skipped=1 code-objects=0 diagnostics=>=1")) << summary;
  const std::string jsonl = read_text_file(diagnostics);
  EXPECT_EQ(std::count(jsonl.begin(), jsonl.end(), '\n'), 1) << jsonl;
  EXPECT_TRUE(contains(jsonl, "\"kernel_name\":\"hazard\"")) << jsonl;

  const std::string with_parity =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --all-code-objects --skip-unsupported --diagnostics-jsonl " +
      shell_quote(diagnostics.string()) + " --counter-parity-jsonl " +
      shell_quote(parity.string()) + " > " + shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(with_parity.c_str()), 4)) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "skipped=1 code-objects=0 diagnostics=>=1"))
      << read_text_file(output);
  const std::string with_parity_jsonl = read_text_file(diagnostics);
  EXPECT_EQ(std::count(with_parity_jsonl.begin(), with_parity_jsonl.end(), '\n'), 1)
      << with_parity_jsonl;
  EXPECT_TRUE(contains(with_parity_jsonl, "\"kernel_name\":\"hazard\"")) << with_parity_jsonl;

  const std::string parity_only =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --all-code-objects --skip-unsupported --check-counter-parity > " +
      shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(parity_only.c_str()), 4)) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "skipped=1 code-objects=0 diagnostics=>=1"))
      << read_text_file(output);

  for (bool check_parity : {false, true}) {
    const std::string exhaustive =
        shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
        " --exhaustive --target gfx1201 --summary-only --no-fail --diagnostics-jsonl " +
        shell_quote(diagnostics.string()) + (check_parity ? " --check-counter-parity" : "") +
        " > " + shell_quote(output.string());
    EXPECT_TRUE(command_exited_with(std::system(exhaustive.c_str()), 2)) << read_text_file(output);
    EXPECT_TRUE(contains(read_text_file(output), "code-objects=0/1 kernels=1/2"))
        << read_text_file(output);
    const std::string rows = read_text_file(diagnostics);
    EXPECT_EQ(std::count(rows.begin(), rows.end(), '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
  }
}

TEST(RjWaitcheck, DiagnosticWriterRecoversEntriesWithUncoveredExecutableSections) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "extra-section.co";
  const auto diagnostics = dir.path / "hazards.jsonl";
  auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000U, 0x80000008U, 0x7E020300U, 0xBF810000U}}, {"clean", {0xBF810000U}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto *header = reinterpret_cast<const rocjitsu::Elf64_Ehdr *>(image.data());
  auto *sections = reinterpret_cast<rocjitsu::Elf64_Shdr *>(image.data() + header->e_shoff);
  sections[2].sh_flags |= rocjitsu::SHF_EXECINSTR; // .rodata is outside the CFG.
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string skip = "--all-code-objects --skip-unsupported";
  const std::string writer = " --diagnostics-jsonl " + shell_quote(diagnostics.string());
  const auto text = run_waitcheck(input, skip, 4);
  EXPECT_TRUE(contains(text.out, "missing s_waitcnt vmcnt(0)")) << text.out;
  for (const std::string parity : {"", " --check-counter-parity"}) {
    const auto scan = run_waitcheck(input, skip + writer + parity, 4);
    EXPECT_TRUE(contains(scan.out, "skipped=1 code-objects=0 diagnostics=>=1")) << scan.out;
    const std::string rows = read_text_file(diagnostics);
    EXPECT_EQ(std::ranges::count(rows, '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
  }
  const auto strict = run_waitcheck(input, "--exhaustive --target gfx950" + writer, 2);
  EXPECT_TRUE(contains(strict.out, "code-objects=0/1 kernels=2/2")) << strict.out;
  EXPECT_TRUE(contains(strict.out, "diagnostics=>=1 analysis-errors=1")) << strict.out;
}

TEST(RjWaitcheck, RecoverySharesDiagnosticBudgetAcrossKernels) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = temp_dir.path / "mixed-gfx1201.co";
  const auto output = temp_dir.path / "stdout.txt";
  const std::vector<uint32_t> hazard{0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U,
                                     0xBFB00000U};
  auto unresolved = hazard;
  unresolved.back() = rocjitsu::waitcheck_test::s_setpc_b64_word(8);
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"undecodable", {0x00800000U}},
       {"unresolved", unresolved},
       {"first", hazard},
       {"second", hazard},
       {"third", hazard}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  for (const std::string mode : {"", "--all-code-objects"}) {
    const auto run = [&](const std::string &flags) {
      const std::string command = shell_quote(g_waitcheck_tool.string()) + " --skip-unsupported " +
                                  mode + " " + flags + " " + shell_quote(input.string()) + " > " +
                                  shell_quote(output.string());
      EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 4)) << command;
      return read_text_file(output);
    };
    SCOPED_TRACE(mode);
    for (bool stop : {false, true}) {
      const std::string text = run(stop ? "--stop-after-first-diagnostic" : "--max-diagnostics 1");
      EXPECT_FALSE(contains(text, ":kernel=unresolved@")) << text;
      EXPECT_TRUE(contains(text, ":kernel=first@")) << text;
      EXPECT_FALSE(contains(text, ":kernel=second@")) << text;
      EXPECT_FALSE(contains(text, ":kernel=third@")) << text;
      EXPECT_TRUE(contains(text, stop ? "diagnostics=>=1" : "diagnostics=>=3")) << text;
      if (!stop) {
        EXPECT_TRUE(contains(text, "omitted 2 diagnostic(s) after limit")) << text;
      }
    }
    const std::string summary =
        run("--stop-after-first-diagnostic --max-diagnostics 0 --summary-only");
    EXPECT_EQ(std::ranges::count(summary, '\n'), 1) << summary;
    EXPECT_TRUE(contains(summary, "diagnostics=>=1")) << summary;
  }
}

TEST(RjWaitcheck, UnindexedDescriptorMakesObjectIncompleteButPreservesSibling) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = temp_dir.path / "unindexed-gfx1201.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(
      /*hazardous_sibling=*/true);
  ASSERT_TRUE(write_binary_file(input, image));
  const auto run = [&](const std::string &flags) {
    const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                                shell_quote(input.string()) + " " + flags + " > " +
                                shell_quote(output.string()) + " 2> " + shell_quote(error.string());
    return std::system(command.c_str());
  };

  EXPECT_TRUE(command_exited_with(
      run("--exhaustive --target gfx1201 --no-fail --summary-only --diagnostics-jsonl " +
          shell_quote(diagnostics.string())),
      2));
  const std::string summary = read_text_file(output);
  EXPECT_TRUE(contains(summary, "code-objects=0/1 kernels=1/2")) << summary;
  EXPECT_TRUE(contains(summary, "diagnostics=>=1 analysis-errors=1")) << summary;
  EXPECT_TRUE(contains(read_text_file(error), "unindexed.kd")) << read_text_file(error);
  const std::string rows = read_text_file(diagnostics);
  EXPECT_EQ(std::ranges::count(rows, '\n'), 1) << rows;
  EXPECT_TRUE(contains(rows, "\"kernel_name\":\"sibling\"")) << rows;

  EXPECT_TRUE(command_exited_with(run("--list-kernels"), 2));
  EXPECT_TRUE(contains(read_text_file(error), "unindexed.kd")) << read_text_file(error);
  EXPECT_TRUE(command_succeeded(run("--list-kernels --skip-unsupported")));
  EXPECT_TRUE(read_text_file(output).empty());
}

TEST(RjWaitcheck, EntrySelectionRejectsUnindexedAliasesInSelectedWaveModes) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "alias.co";
  for (bool same_wave : {false, true}) {
    ASSERT_TRUE(write_binary_file(
        input, rocjitsu::waitcheck_test::make_gfx1201_unindexed_alias_code_object(same_wave)));
    const auto all_waves = run_waitcheck(input, "--kernel-entry 0", 2);
    EXPECT_TRUE(contains(all_waves.err, "alias.kd")) << all_waves.err;
    const auto wave32 = run_waitcheck(input, "--kernel-entry 0 --wave-size 32", same_wave ? 2 : 0);
    if (same_wave) {
      EXPECT_TRUE(contains(wave32.err, "alias.kd")) << wave32.err;
    } else {
      EXPECT_TRUE(contains(wave32.out, "diagnostics=0")) << wave32.out;
    }
  }
}

TEST(RjWaitcheck, ParityFallbackCountsKernelAfterIncompleteEntry) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "mixed-gfx1201.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"incomplete", {0x00800000U}},
       {"hazard", {0xEE05007CU, 0x00000000U, 0x00000008U, 0x7E020300U, 0xBFB00000U}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);
  ASSERT_TRUE(write_binary_file(input, image));

  for (bool check_parity : {false, true}) {
    const std::string command =
        shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
        " --exhaustive --target gfx1201 --summary-only --no-fail --diagnostics-jsonl " +
        shell_quote(diagnostics.string()) + (check_parity ? " --check-counter-parity" : "") +
        " > " + shell_quote(output.string());
    EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2)) << read_text_file(output);
    EXPECT_TRUE(contains(read_text_file(output), "code-objects=0/1 kernels=1/2"))
        << read_text_file(output);
    const std::string rows = read_text_file(diagnostics);
    EXPECT_EQ(std::count(rows.begin(), rows.end(), '\n'), 1) << rows;
    EXPECT_TRUE(contains(rows, "\"kernel_name\":\"hazard\"")) << rows;
  }
}

TEST(RjWaitcheck, ExhaustiveWritesLosslessGfx950CounterParityJsonl) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "counter_parity_gfx950.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto diagnostics = temp_dir.path / "counter-parity.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"strong_wait",
        {0xE0501000u, 0x80000008u, // buffer_load_dword v0, v8, s[0:3] offen
         0xE05D1000u, 0x80100008u, // buffer_load_dwordx4 ... lds
         0xBF8C0F70u,              // s_waitcnt vmcnt(0); vmcnt(1) is sufficient
         0x7E020300u,              // v_mov_b32 v1, v0
         0xBF810000u}}},           // s_endpgm
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --exhaustive --target gfx950 --summary-only --no-fail -j2 "
                              "--counter-parity-jsonl " +
                              shell_quote(diagnostics.string()) + " > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);
  const std::string diagnostic_text = read_text_file(diagnostics);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "parity-fields=1 parity-exact=0")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "counter-underaccounting=1 unmodeled-waits=0")) << stdout_text;
  EXPECT_EQ(std::count(diagnostic_text.begin(), diagnostic_text.end(), '\n'), 1);
  EXPECT_TRUE(contains(diagnostic_text, "\"schema\":\"rj-waitcheck-counter-parity-v1\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kind\":\"modeled-counter-underaccounting\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"catalog_key\":\"gfx950/modeled/loadcnt/use/"
                                        "vgpr/buffer_load_dword/v_mov_b32_e32\""))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"root_cause_status\":\"untriaged\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"kernel_name\":\"strong_wait\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"counter\":\"loadcnt\"")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"emitted_count\":0,\"required_count\":1"))
      << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"has_required_dependency\":true")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "\"repro_argv\":[")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "--check-counter-parity")) << diagnostic_text;
  EXPECT_TRUE(contains(diagnostic_text, "--kernel-entry")) << diagnostic_text;

  const std::string visible_command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx950 --no-fail --check-counter-parity "
      "--counter-parity-jsonl " +
      shell_quote(diagnostics.string()) + " > " + shell_quote(output.string());
  EXPECT_TRUE(command_succeeded(std::system(visible_command.c_str())));
  EXPECT_FALSE(contains(read_text_file(output), "omitted"));

  const auto descriptorless = temp_dir.path / "counter_parity_without_descriptor_gfx950.co";
  ASSERT_TRUE(
      write_binary_file(descriptorless, rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(
                                            {0xE0501000u, 0x80000008u, 0xE05D1000u, 0x80100008u,
                                             0xBF8C0F70u, 0x7E020300u, 0xBF810000u},
                                            rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950)));
  const std::string fallback_command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(descriptorless.string()) +
      " --exhaustive --target gfx950 --no-fail --counter-parity-jsonl " +
      shell_quote(diagnostics.string()) + " > " + shell_quote(output.string()) + " 2> " +
      shell_quote(error.string());
  EXPECT_FALSE(command_succeeded(std::system(fallback_command.c_str())));
  EXPECT_TRUE(
      contains(read_text_file(error), "descriptorless code needs an explicit entry offset"));

  const auto multi_input = temp_dir.path / "counter_parity_multi_gfx950.co";
  const auto multi_diagnostics = temp_dir.path / "counter-parity-multi.jsonl";
  const auto multi_image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"strong_wait",
        {0xE0501000u, 0x80000008u, 0xE05D1000u, 0x80100008u, 0xBF8C0F70u, 0x7E020300u,
         0xBF810000u}},
       {"clean", {0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(multi_input, multi_image));
  const std::string multi_command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(multi_input.string()) +
      " --exhaustive --target gfx950 --summary-only --no-fail --counter-parity-jsonl " +
      shell_quote(multi_diagnostics.string()) + " > " + shell_quote(output.string());
  ASSERT_TRUE(command_succeeded(std::system(multi_command.c_str())));
  const std::string multi_jsonl = read_text_file(multi_diagnostics);
  EXPECT_EQ(std::count(multi_jsonl.begin(), multi_jsonl.end(), '\n'), 1) << multi_jsonl;
  EXPECT_FALSE(contains(multi_jsonl, "--wave-size")) << multi_jsonl;
  const std::string replay_script =
      "import json,subprocess,sys; "
      "row=json.loads(open(sys.argv[1]).readline()); "
      "run=subprocess.run(row['repro_argv'],capture_output=True,text=True); "
      "assert run.returncode == 0, run.stderr; "
      "assert 'counter-underaccounting=1' in run.stdout, run.stdout";
  const std::string replay =
      "python3 -c " + shell_quote(replay_script) + " " + shell_quote(multi_diagnostics.string());
  EXPECT_TRUE(command_succeeded(std::system(replay.c_str())));
}

TEST(RjWaitcheck, ParitySummariesReportIndeterminateGroupsWithoutCheckedFields) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto input = dir.path / "vskip.co";
  // An unknown VSKIP makes the move conditional.
  const auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBF108002U, 0xBF8C0F70U, 0x7E040300U, 0xBF108080U, 0xBF810000U},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const auto ordinary = run_waitcheck(input, "", 0);
  EXPECT_FALSE(contains(ordinary.out, "parity-indeterminate")) << ordinary.out;
  const auto selected = run_waitcheck(input, "--check-counter-parity", 0);
  EXPECT_TRUE(contains(selected.out, "parity-fields=0")) << selected.out;
  EXPECT_TRUE(contains(selected.out, "parity-indeterminate=1")) << selected.out;
  const auto batch = run_waitcheck(input, "--check-counter-parity --summary-only", 0);
  EXPECT_TRUE(contains(batch.out, "diagnostics=0")) << batch.out;
  EXPECT_TRUE(contains(batch.out, "parity-indeterminate=1")) << batch.out;
}

TEST(RjWaitcheck, CounterParityJsonlPreservesSharedWaitAcrossEntries) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "shared_wait_gfx950.co";
  const auto baseline_output = temp_dir.path / "baseline.txt";
  const auto jsonl_output = temp_dir.path / "jsonl.txt";
  const auto parity_jsonl = temp_dir.path / "parity.jsonl";
  const auto diagnostic_jsonl = temp_dir.path / "diagnostics.jsonl";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"dependent", {0xE0501000u, 0x80000008u, 0xBF820004u}},
       {"independent",
        {0xE0501000u, 0x80000008u, 0xE0501000u, 0x80000208u, 0xBF8C0F70u, 0x7E020300u,
         0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string common = shell_quote(g_waitcheck_tool.string()) + " " +
                             shell_quote(input.string()) +
                             " --exhaustive --target gfx950 --summary-only --no-fail ";
  const std::string baseline =
      common + "--check-counter-parity > " + shell_quote(baseline_output.string());
  ASSERT_TRUE(command_succeeded(std::system(baseline.c_str())));
  const std::string expected = read_text_file(baseline_output);
  EXPECT_TRUE(contains(expected, "parity-fields=1 parity-exact=1 counter-underaccounting=0"))
      << expected;

  for (bool include_diagnostics : {false, true}) {
    const std::string command =
        common +
        (include_diagnostics ? "--diagnostics-jsonl " + shell_quote(diagnostic_jsonl.string()) + " "
                             : "") +
        "--counter-parity-jsonl " + shell_quote(parity_jsonl.string()) + " > " +
        shell_quote(jsonl_output.string());
    ASSERT_TRUE(command_succeeded(std::system(command.c_str())));
    EXPECT_EQ(read_text_file(jsonl_output), expected);
    EXPECT_TRUE(read_text_file(parity_jsonl).empty());
    if (include_diagnostics) {
      EXPECT_TRUE(read_text_file(diagnostic_jsonl).empty());
    }
  }

  const auto mixed_input = temp_dir.path / "mixed-objects-gfx950";
  const auto clean = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"clean", {0xBF810000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto mixed = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(image), 1, true),
       make_compressed_offload_bundle(make_clang_offload_bundle(clean), 1, true)});
  ASSERT_TRUE(write_binary_file(mixed_input, mixed));
  const std::string mixed_command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(mixed_input.string()) +
      " --exhaustive --target gfx950 --summary-only --no-fail --counter-parity-jsonl " +
      shell_quote(parity_jsonl.string()) + " > " + shell_quote(jsonl_output.string());
  ASSERT_TRUE(command_succeeded(std::system(mixed_command.c_str())));
  const std::string mixed_summary = read_text_file(jsonl_output);
  EXPECT_TRUE(contains(mixed_summary, "code-objects=2/2 kernels=3/3")) << mixed_summary;
  EXPECT_TRUE(contains(mixed_summary, "parity-fields=1 parity-exact=1")) << mixed_summary;
  EXPECT_TRUE(read_text_file(parity_jsonl).empty());
}

TEST(RjWaitcheck, AnalyzesGfx942CodeObject) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "missing_wait_gfx942.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx942_missing_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx942 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_exited_with(status, 4)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 3> expected = {
      "missing_wait_gfx942.co:gfx942[0]: instructions=2 memory-events=1 diagnostics=1",
      "missing s_waitcnt vmcnt(0)", "diagnostics=1"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, AnalyzesGfx1100CodeObject) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "missing_wait_gfx1100.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx1100_missing_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx1100 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_exited_with(status, 4)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 3> expected = {
      "missing_wait_gfx1100.co:gfx1100[0]: instructions=2 memory-events=1 diagnostics=1",
      "missing s_waitcnt vmcnt(0)", "diagnostics=1"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, AnalyzesGfx1250CodeObject) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "vmax_u64_gfx1250.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx1250_vmax_u64_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx1250 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 2> expected = {
      "vmax_u64_gfx1250.co:gfx1250[0]: instructions=1 memory-events=0 diagnostics=0",
      "diagnostics=0"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, MaxDiagnosticsZeroKeepsHazardStatusWithoutDetails) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto input = temp_dir.path / "missing_wait_gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) +
                              " --target gfx1200 --max-diagnostics 0 --no-fail > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "diagnostics=1")) << stdout_text;
  EXPECT_TRUE(contains(stdout_text, "omitted 1 diagnostic(s) after limit")) << stdout_text;
  EXPECT_FALSE(contains(stdout_text, "missing s_wait_loadcnt")) << stdout_text;
}

TEST(RjWaitcheck, StorageCapReportsExactTotalAndOmittedCount) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj_waitcheck_counts_" + std::to_string(getpid())));
  const auto input = temp_dir.path / "counts.co";
  const auto output = temp_dir.path / "stdout.txt";
  for (bool clean : {false, true}) {
    ASSERT_TRUE(write_binary_file(
        input, rocjitsu::waitcheck_test::make_diagnostic_count_code_object(80, clean)));
    for (const std::string cap : {"", " --max-diagnostics 100", " --max-diagnostics 80"}) {
      SCOPED_TRACE(cap);
      const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                                  shell_quote(input.string()) +
                                  " --target gfx1201 --all-code-objects --no-fail" + cap + " > " +
                                  shell_quote(output.string());
      ASSERT_TRUE(command_succeeded(std::system(command.c_str())));
      const std::string text = read_text_file(output);
      EXPECT_TRUE(contains(text, clean ? "diagnostics=0" : "diagnostics=80")) << text;
      EXPECT_FALSE(contains(text, "diagnostics=>=")) << text;
      if (!clean && cap.empty()) {
        EXPECT_TRUE(contains(text, "omitted 48 diagnostic(s) after limit")) << text;
      } else {
        EXPECT_FALSE(contains(text, "omitted")) << text;
      }
    }
  }
}

TEST(RjWaitcheck, LosslessWritersKeepIndependentDiagnosticLimits) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj_waitcheck_counts_" + std::to_string(getpid())));
  const auto input = temp_dir.path / "counts.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto report = temp_dir.path / "report.jsonl";
  constexpr auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  std::vector<std::pair<std::string, std::vector<uint32_t>>> kernels;
  for (int i = 0; i < 33; ++i) {
    kernels.push_back(
        {"hazard" + std::to_string(i), {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}});
    // The second load targets LDS. Only the first load must finish before the move.
    kernels.push_back({"strong_wait" + std::to_string(i),
                       {0xE0501000u, 0x80000008u, 0xE05D1000u, 0x80100008u, 0xBF8C0F70u,
                        0x7E020300u, 0xBF810000u}});
  }
  const auto run = [&](const std::string &flags) {
    const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                                shell_quote(input.string()) + " --all-code-objects " + flags + " " +
                                shell_quote(report.string()) + " > " + shell_quote(output.string());
    EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 4)) << flags;
    return read_text_file(output);
  };

  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(kernels, target)));
  const std::string parity = run("--counter-parity-jsonl");
  EXPECT_TRUE(contains(parity, "omitted 1 diagnostic(s) after limit")) << parity;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
  const std::string hazards = run("--check-counter-parity --diagnostics-jsonl");
  EXPECT_TRUE(contains(hazards, "omitted additional counter-underaccounting diagnostic(s)"))
      << hazards;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
  const std::string summary = run("--summary-only --check-counter-parity --diagnostics-jsonl");
  EXPECT_TRUE(contains(summary, "diagnostics=33 counter-underaccounting=33")) << summary;
  EXPECT_EQ(std::ranges::count(summary, '\n'), 1);
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);

  // A truncated load forces recovery. Only completed entries' hazards survive.
  kernels.push_back({"truncated", {0xE0501000u}});
  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(kernels, target)));
  const std::string recovered = run("--skip-unsupported --counter-parity-jsonl");
  EXPECT_TRUE(contains(recovered, "diagnostics=>=33")) << recovered;
  EXPECT_TRUE(contains(recovered, "omitted 1 diagnostic(s) after limit")) << recovered;
  EXPECT_TRUE(read_text_file(report).empty());
  const std::string recovered_summary =
      run("--skip-unsupported --summary-only --check-counter-parity --diagnostics-jsonl");
  EXPECT_TRUE(contains(recovered_summary, "diagnostics=>=33")) << recovered_summary;
  EXPECT_EQ(std::ranges::count(read_text_file(report), '\n'), 33);
}

TEST(RjWaitcheck, BatchSkipsUnsupportedInputs) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto missing = temp_dir.path / "missing_wait_gfx1200.co";
  const auto correct = temp_dir.path / "correct_wait_gfx1200.co";
  const auto unsupported = temp_dir.path / "unsupported.txt";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(write_binary_file(missing,
                                rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unsupported);
    out << "not an ELF";
  }

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(missing.string()) + " " + shell_quote(correct.string()) +
                              " " + shell_quote(unsupported.string()) +
                              " --all-code-objects --skip-unsupported --no-fail > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 5> expected = {
      "missing_wait_gfx1200.co:gfx1200[0]: instructions=2 memory-events=1 diagnostics=1",
      "correct_wait_gfx1200.co:gfx1200[0]: instructions=3 memory-events=1 diagnostics=0",
      "unsupported.txt: skipped: failed to parse input executable or code object",
      "missing s_wait_loadcnt 0",
      "rj_waitcheck: scanned inputs=3 skipped=1 code-objects=2 diagnostics=1"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, SkippedAnalysisDoesNotSetHazardExitStatus) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto clean = temp_dir.path / "clean.co";
  const auto unsupported = temp_dir.path / "unrelated.txt";
  const auto incomplete = temp_dir.path / "incomplete.co";
  const auto output = temp_dir.path / "stdout.txt";
  ASSERT_TRUE(
      write_binary_file(clean, rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream text(unsupported);
    text << "unrelated input";
  }
  std::vector<uint32_t> incomplete_words;
  rocjitsu::waitcheck_test::append_inst(incomplete_words,
                                        rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(incomplete_words,
                                        rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  incomplete_words.push_back(rocjitsu::waitcheck_test::s_setpc_b64_word(8));
  ASSERT_TRUE(write_binary_file(
      incomplete, rocjitsu::waitcheck_test::make_gfx1201_code_object(incomplete_words)));
  for (const auto &skipped : {unsupported, incomplete}) {
    for (std::string_view mode : {"", " --all-code-objects"}) {
      const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                                  shell_quote(clean.string()) + " " +
                                  shell_quote(skipped.string()) + std::string(mode) +
                                  " --skip-unsupported > " + shell_quote(output.string());
      EXPECT_TRUE(command_succeeded(std::system(command.c_str()))) << command << '\n'
                                                                   << read_text_file(output);
      EXPECT_TRUE(contains(read_text_file(output), "skipped=1 code-objects=1 diagnostics=0"))
          << read_text_file(output);
    }
  }
}

TEST(RjWaitcheck, SkippedBatchCountsOnlyEmittedDiagnostics) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "partially-analyzed.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";

  std::vector<uint32_t> hazard;
  rocjitsu::waitcheck_test::append_inst(hazard, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazard, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazard.push_back(0xBFB00000u);
  std::vector<uint32_t> incomplete = hazard;
  incomplete.back() = rocjitsu::waitcheck_test::s_setpc_b64_word(8);
  const auto image =
      rocjitsu::waitcheck_test::make_gfx1201_multi_kernel_code_object({{"hazard", hazard},
                                                                       {"clean-1", {0xBFB00000u}},
                                                                       {"clean-2", {0xBFB00000u}},
                                                                       {"clean-3", {0xBFB00000u}},
                                                                       {"incomplete", incomplete}});
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string base_command = shell_quote(g_waitcheck_tool.string()) + " " +
                                   shell_quote(input.string()) +
                                   " --all-code-objects --target gfx1201 --skip-unsupported";
  const std::string skipped_command = base_command + " > " + shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(skipped_command.c_str()), 4))
      << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "skipped=1 code-objects=0 diagnostics=>=1"))
      << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "missing s_wait")) << read_text_file(output);

  const std::string count_only = base_command +
                                 " --max-diagnostics 0 --stop-after-first-diagnostic "
                                 "--summary-only > " +
                                 shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(count_only.c_str()), 4)) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "diagnostics=>=1")) << read_text_file(output);

  const std::string jsonl_command = base_command + " --diagnostics-jsonl " +
                                    shell_quote(diagnostics.string()) + " > " +
                                    shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(jsonl_command.c_str()), 4)) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "skipped=1 code-objects=0 diagnostics=>=1"))
      << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(diagnostics), "\"kernel_name\":\"hazard\""))
      << read_text_file(diagnostics);
}

TEST(RjWaitcheck, ListingModeDoesNotTruncateAnalysisReports) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "clean.co";
  const auto report = temp_dir.path / "report.jsonl";
  const auto output = temp_dir.path / "stdout.txt";
  ASSERT_TRUE(
      write_binary_file(input, rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  for (std::string_view listing : {"--list-code-objects", "--list-kernels"}) {
    for (std::string_view flag : {"--diagnostics-jsonl", "--counter-parity-jsonl"}) {
      {
        std::ofstream stream(report);
        stream << "preserve this report\n";
      }
      const std::string command =
          shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
          " --all-code-objects " + std::string(listing) + " " + std::string(flag) + " " +
          shell_quote(report.string()) + " > " + shell_quote(output.string()) + " 2>&1";
      EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 1)) << command;
      EXPECT_EQ(read_text_file(report), "preserve this report\n");
    }
  }
}

TEST(RjWaitcheck, DiagnosticJsonlReplayHandlesDashPrefixedInput) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "-kernel.o";
  const auto diagnostics = temp_dir.path / "diagnostics.jsonl";
  const auto output = temp_dir.path / "stdout.txt";
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazard", {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(input, image));
  const std::string tool = shell_quote(std::filesystem::absolute(g_waitcheck_tool).string());
  const std::string scan = "cd " + shell_quote(temp_dir.path.string()) + " && " + tool +
                           " --exhaustive --target gfx950 --no-fail --diagnostics-jsonl " +
                           shell_quote(diagnostics.string()) + " -- -kernel.o > " +
                           shell_quote(output.string());
  ASSERT_TRUE(command_succeeded(std::system(scan.c_str())));
  const std::string rows = read_text_file(diagnostics);
  EXPECT_TRUE(contains(rows, "\"--\",\"-kernel.o\"")) << rows;
  constexpr std::string_view marker = "\"repro_command\":\"";
  const size_t start = rows.find(marker);
  ASSERT_NE(start, std::string::npos) << rows;
  const size_t end = rows.find('"', start + marker.size());
  ASSERT_NE(end, std::string::npos) << rows;
  const std::string replay = "cd " + shell_quote(temp_dir.path.string()) + " && " +
                             rows.substr(start + marker.size(), end - start - marker.size()) +
                             " > " + shell_quote(output.string());
  EXPECT_TRUE(command_succeeded(std::system(replay.c_str()))) << replay;
  EXPECT_TRUE(contains(read_text_file(output), "diagnostics=1"));
}

TEST(RjWaitcheck, ExhaustiveChecksStandaloneHipBundles) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto corpus = temp_dir.path / "corpus";
  std::filesystem::create_directory(corpus);
  const auto input = corpus / "hazard.fatbin";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  const auto clean = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto missing = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0x7E020300u, 0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(corpus / "clean.co", clean));
  const auto raw = make_clang_offload_bundle(missing);
  const std::string command = shell_quote(g_waitcheck_tool.string()) +
                              " --exhaustive --target gfx950 " + shell_quote(corpus.string()) +
                              " > " + shell_quote(output.string()) + " 2> " +
                              shell_quote(error.string());
  for (bool compressed : {false, true}) {
    SCOPED_TRACE(compressed);
    auto bundle = compressed ? make_compressed_offload_bundle(raw, 3, true) : raw;
    ASSERT_FALSE(bundle.empty());
    ASSERT_TRUE(write_binary_file(input, bundle));
    EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 4)) << read_text_file(error);
    const std::string text = read_text_file(output);
    EXPECT_TRUE(contains(text, "ignored=0 code-objects=2/2 kernels=2/2")) << text;
    EXPECT_TRUE(contains(text, "diagnostics=1 analysis-errors=0")) << text;
    EXPECT_TRUE(contains(text, "missing s_waitcnt vmcnt(0)")) << text;

    // Even a truncated header with only the bundle magic identifies GPU input.
    bundle.resize(compressed ? 4 : 24);
    ASSERT_TRUE(write_binary_file(input, bundle));
    EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2)) << read_text_file(error);
    EXPECT_TRUE(contains(read_text_file(output), "ignored=0 code-objects=1/1 kernels=1/1"));
    EXPECT_TRUE(contains(read_text_file(output), "analysis-errors=1"));
    EXPECT_TRUE(contains(read_text_file(error), "recognized GPU input failed to parse"));
  }
}

TEST(RjWaitcheck, ExhaustiveRecognizesTruncatedAmdgpuElfHeaders) {
  const TempDir dir(std::filesystem::temp_directory_path() /
                    ("rj_waitcheck_smoke_" + std::to_string(getpid())));
  const auto corpus = dir.path / "corpus";
  std::filesystem::create_directory(corpus);
  const auto input = corpus / "truncated";
  auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBF810000U}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  ASSERT_TRUE(write_binary_file(corpus / "clean.co", image));
  const std::string flags = "--exhaustive --target gfx950 --summary-only";
  // The AMDGPU machine field ends at byte 20 and the target flags at 52.
  for (size_t size : {52u, 20u}) {
    image.resize(size);
    ASSERT_TRUE(write_binary_file(input, image));
    const auto result = run_waitcheck(corpus, flags, 2);
    EXPECT_TRUE(contains(result.out, "ignored=0 code-objects=1/1")) << result.out;
    EXPECT_TRUE(contains(result.out, "analysis-errors=1")) << result.out;
    EXPECT_TRUE(contains(result.err, "recognized GPU input failed to parse")) << result.err;
  }
  const uint16_t host = rocjitsu::EM_X86_64;
  std::memcpy(image.data() + 18, &host, sizeof(host));
  ASSERT_TRUE(write_binary_file(input, image));
  const auto result = run_waitcheck(corpus, flags, 0);
  EXPECT_TRUE(contains(result.out, "ignored=1 code-objects=1/1")) << result.out;
}

TEST(RjWaitcheck, ExhaustiveCountsMalformedHipInputAsAnalysisError) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "damaged.so";
  const auto clean = temp_dir.path / "clean.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto code_object = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xE0501000u, 0x80000008u, 0xBF8C0F70u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto image = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(code_object), 1, true)});
  rocjitsu::Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  rocjitsu::Elf64_Shdr section{};
  std::memcpy(&section, image.data() + ehdr.e_shoff + sizeof(section), sizeof(section));
  section.sh_size = 1;
  std::memcpy(image.data() + ehdr.e_shoff + sizeof(section), &section, sizeof(section));
  ASSERT_TRUE(write_binary_file(input, image));
  ASSERT_TRUE(write_binary_file(clean, code_object));
  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " " + shell_quote(clean.string()) +
                              " --exhaustive --target gfx950 --summary-only > " +
                              shell_quote(output.string());
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  const std::string result = read_text_file(output);
  EXPECT_TRUE(contains(result, "analysis-errors=1")) << result;
  EXPECT_TRUE(contains(result, "ignored=0")) << result;
  EXPECT_TRUE(contains(result, "code-objects=1/1 kernels=1/1")) << result;
}

TEST(RjWaitcheck, BatchSkipsUndecodableCodeObjects) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto invalid = temp_dir.path / "invalid_inst_gfx1200.co";
  const auto correct = temp_dir.path / "correct_wait_gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(write_binary_file(
      invalid, rocjitsu::waitcheck_test::make_gfx1200_invalid_instruction_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(invalid.string()) + " " + shell_quote(correct.string()) +
                              " --all-code-objects --skip-unsupported --no-fail > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 4> expected = {
      "invalid_inst_gfx1200.co: skipped: waitcheck analysis failed for gfx1200[0]: "
      "decode failed while building CFG: Invalid instruction opcode: 800000",
      "correct_wait_gfx1200.co:gfx1200[0]: instructions=3 memory-events=1 diagnostics=0",
      "rj_waitcheck: scanned inputs=2 skipped=1 code-objects=1 diagnostics=0", "diagnostics=0"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, BatchSkipsRelocatableCodeObjects) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto intermediate = temp_dir.path / "intermediate_gfx1200.o";
  const auto correct = temp_dir.path / "correct_wait_gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";

  ASSERT_TRUE(write_binary_file(
      intermediate, rocjitsu::waitcheck_test::make_relocatable_code_object(
                        rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object())));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));

  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(intermediate.string()) + " " +
      shell_quote(correct.string()) + " --all-code-objects --skip-unsupported --no-fail > " +
      shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 3> expected = {
      "intermediate_gfx1200.o: skipped: waitcheck analysis failed for gfx1200[0]: "
      "relocatable AMDGPU objects are not final loadable code objects",
      "correct_wait_gfx1200.co:gfx1200[0]: instructions=3 memory-events=1 diagnostics=0",
      "rj_waitcheck: scanned inputs=2 skipped=1 code-objects=1 diagnostics=0"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, RecursiveDirectorySweepScansNestedCorpusFiles) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  const auto nested = corpus / "nested";
  const auto missing = nested / "missing_wait_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unsupported = nested / "unsupported.txt";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(nested);

  ASSERT_TRUE(write_binary_file(missing,
                                rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unsupported);
    out << "not an ELF";
  }

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(corpus.string()) +
                              " --recursive --all-code-objects --skip-unsupported --no-fail > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;

  const std::array<std::string_view, 5> expected = {
      "correct_wait_gfx1200.co:gfx1200[0]: instructions=3 memory-events=1 diagnostics=0",
      "missing_wait_gfx1200.co:gfx1200[0]: instructions=2 memory-events=1 diagnostics=1",
      "unsupported.txt: skipped: failed to parse input executable or code object",
      "missing s_wait_loadcnt 0",
      "rj_waitcheck: scanned inputs=3 skipped=1 code-objects=2 diagnostics=1"};
  for (const std::string_view needle : expected) {
    EXPECT_TRUE(contains(stdout_text, needle))
        << "missing expected output fragment: " << needle << "\noutput:\n"
        << stdout_text;
  }
}

TEST(RjWaitcheck, RecursiveSweepReusesItsReportWithoutReplacingCodeObject) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto corpus = temp_dir.path / "corpus";
  const auto input = corpus / "missing_wait_gfx942.co";
  const auto report = corpus / "hazards.jsonl";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(corpus);
  const auto image = rocjitsu::waitcheck_test::make_gfx942_missing_wait_code_object();
  ASSERT_TRUE(write_binary_file(input, image));

  const std::string common = shell_quote(g_waitcheck_tool.string()) + " " +
                             shell_quote(corpus.string()) +
                             " --exhaustive --target gfx942 --summary-only --no-fail "
                             "--diagnostics-jsonl ";
  const std::string command = common + shell_quote(report.string()) + " > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  for (int run = 0; run < 2; ++run) {
    EXPECT_TRUE(command_succeeded(std::system(command.c_str()))) << read_text_file(error);
    EXPECT_TRUE(contains(read_text_file(output), "files=1 ignored=0 code-objects=1/1 kernels=1/1"))
        << read_text_file(output);
    const std::string rows = read_text_file(report);
    EXPECT_EQ(std::count(rows.begin(), rows.end(), '\n'), 1) << rows;
  }

  const std::string alias = common + shell_quote(input.string()) + " > " +
                            shell_quote(output.string()) + " 2> " + shell_quote(error.string());
  EXPECT_TRUE(command_exited_with(std::system(alias.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "aliases an input")) << read_text_file(error);
  EXPECT_EQ(read_binary_file(input), image);

  std::filesystem::remove(report);
  const auto bundle = corpus / "standalone.hip_fatbin";
  const auto bundle_bytes = make_clang_offload_bundle(image);
  ASSERT_TRUE(write_binary_file(bundle, bundle_bytes));
  std::filesystem::create_hard_link(bundle, report);
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "aliases an input")) << read_text_file(error);
  EXPECT_EQ(read_binary_file(bundle), bundle_bytes);
}

TEST(RjWaitcheck, DanglingReportSymlinkCannotAliasSecondWriter) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));
  const auto input = temp_dir.path / "missing_wait_gfx950.co";
  const auto diagnostics = temp_dir.path / "hazards.jsonl";
  const auto parity = temp_dir.path / "parity.jsonl";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  ASSERT_TRUE(write_binary_file(
      input, rocjitsu::waitcheck_test::make_gfx_code_object(
                 {0xE0501000u, 0x80000008u, 0x7E020300u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950)));
  std::filesystem::create_symlink(parity, diagnostics);
  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
      " --exhaustive --target gfx950 --no-fail --check-counter-parity --diagnostics-jsonl " +
      shell_quote(diagnostics.string()) + " --counter-parity-jsonl " +
      shell_quote(parity.string()) + " > " + shell_quote(output.string()) + " 2> " +
      shell_quote(error.string());
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 2));
  EXPECT_TRUE(contains(read_text_file(error), "aliases an input or another report"))
      << read_text_file(error);
}

TEST(RjWaitcheck, SummaryOnlyRecursiveSweepReportsLowerBoundTotals) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  const auto nested = corpus / "nested";
  const auto missing = nested / "missing_wait_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unsupported = nested / "unsupported.txt";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(nested);

  ASSERT_TRUE(write_binary_file(missing,
                                rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unsupported);
    out << "not an ELF";
  }

  const std::string command =
      shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(corpus.string()) +
      " --recursive --all-code-objects --skip-unsupported --no-fail --max-diagnostics 0 "
      "--stop-after-first-diagnostic --summary-only > " +
      shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text,
                       "rj_waitcheck: scanned inputs=3 skipped=1 code-objects=2 diagnostics=>=1"))
      << stdout_text;
  EXPECT_FALSE(contains(stdout_text, "missing_wait_gfx1200.co:gfx1200")) << stdout_text;
  EXPECT_FALSE(contains(stdout_text, "unsupported.txt: skipped")) << stdout_text;
  EXPECT_FALSE(contains(stdout_text, "missing s_wait_loadcnt")) << stdout_text;
}

TEST(RjWaitcheck, ExhaustiveSweepReportsCompletedKernelTotals) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  const auto missing = corpus / "missing_wait_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unrelated = corpus / "unrelated.txt";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(corpus);

  ASSERT_TRUE(write_binary_file(missing,
                                rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unrelated);
    out << "not an ELF";
  }

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(corpus.string()) +
                              " --exhaustive --target gfx1200 --summary-only > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_exited_with(status, 4)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(stderr_text.empty()) << stderr_text;
  EXPECT_TRUE(contains(stdout_text,
                       "rj_waitcheck: exhaustive files=3 ignored=1 code-objects=2/2 kernels=2/2 "
                       "instructions=5 memory-events=2 diagnostics=1 analysis-errors=0"))
      << stdout_text;
}

TEST(RjWaitcheck, ExhaustiveProgressHasKernelDenominatorWhenForced) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  const auto first = corpus / "first_gfx1200.co";
  const auto second = corpus / "second_gfx1200.co";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(corpus);

  ASSERT_TRUE(
      write_binary_file(first, rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  ASSERT_TRUE(
      write_binary_file(second, rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(corpus.string()) +
                              " --exhaustive --target gfx1200 --summary-only --progress -j16 > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_succeeded(status)) << "stderr:\n"
                                         << stderr_text << "\nstdout:\n"
                                         << stdout_text;
  EXPECT_TRUE(contains(stderr_text, "kernels 0/2 code-objects 0/2")) << stderr_text;
  EXPECT_TRUE(contains(stderr_text, "100% kernels 2/2 code-objects 2/2")) << stderr_text;
  EXPECT_TRUE(contains(stdout_text, "code-objects=2/2 kernels=2/2")) << stdout_text;
}

TEST(RjWaitcheck, ExhaustiveSweepFailsWhenSelectedObjectCannotBeAnalyzed) {
  const TempDir temp_dir(
      std::filesystem::temp_directory_path() /
      ("rj_waitcheck_smoke_" + std::to_string(static_cast<long long>(getpid()))));

  const auto corpus = temp_dir.path / "corpus";
  const auto invalid = corpus / "invalid_inst_gfx1200.co";
  const auto correct = corpus / "correct_wait_gfx1200.co";
  const auto unrelated = corpus / "unrelated.txt";
  const auto output = temp_dir.path / "stdout.txt";
  const auto error = temp_dir.path / "stderr.txt";
  std::filesystem::create_directories(corpus);

  ASSERT_TRUE(write_binary_file(
      invalid, rocjitsu::waitcheck_test::make_gfx1200_invalid_instruction_code_object()));
  ASSERT_TRUE(write_binary_file(correct,
                                rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()));
  {
    std::ofstream out(unrelated);
    out << "not an ELF";
  }

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(corpus.string()) +
                              " --exhaustive --target gfx1200 --summary-only > " +
                              shell_quote(output.string()) + " 2> " + shell_quote(error.string());

  const int status = std::system(command.c_str());
  const std::string stdout_text = read_text_file(output);
  const std::string stderr_text = read_text_file(error);

  ASSERT_TRUE(command_exited_with(status, 2)) << "stderr:\n"
                                              << stderr_text << "\nstdout:\n"
                                              << stdout_text;
  EXPECT_TRUE(contains(stderr_text,
                       "invalid_inst_gfx1200.co: analysis error: waitcheck analysis failed for "
                       "gfx1200[0]: decode failed while building CFG"))
      << stderr_text;
  EXPECT_TRUE(contains(stdout_text,
                       "rj_waitcheck: exhaustive files=3 ignored=1 code-objects=1/2 kernels=1/2 "
                       "instructions=3 memory-events=1 diagnostics=0 analysis-errors=1"))
      << stdout_text;
}

TEST(RjWaitcheck, ExhaustiveSweepRequiresTargetAndFullAnalysis) {
  const auto output = std::filesystem::temp_directory_path() /
                      ("rj_waitcheck_usage_" + std::to_string(static_cast<long long>(getpid())));
  const std::string command = shell_quote(g_waitcheck_tool.string()) +
                              " . --exhaustive > /dev/null 2> " + shell_quote(output.string());
  int status = std::system(command.c_str());
  std::string stderr_text = read_text_file(output);
  EXPECT_TRUE(command_exited_with(status, 1)) << stderr_text;
  EXPECT_TRUE(contains(stderr_text, "--exhaustive requires --target")) << stderr_text;

  const std::string stop_command =
      shell_quote(g_waitcheck_tool.string()) +
      " . --exhaustive --target gfx1200 --stop-after-first-diagnostic > /dev/null 2> " +
      shell_quote(output.string());
  status = std::system(stop_command.c_str());
  stderr_text = read_text_file(output);
  std::filesystem::remove(output);
  EXPECT_TRUE(command_exited_with(status, 1)) << stderr_text;
  EXPECT_TRUE(
      contains(stderr_text, "--stop-after-first-diagnostic cannot be used with --exhaustive"))
      << stderr_text;

  const std::string progress_command = shell_quote(g_waitcheck_tool.string()) +
                                       " . --progress > /dev/null 2> " +
                                       shell_quote(output.string());
  status = std::system(progress_command.c_str());
  stderr_text = read_text_file(output);
  std::filesystem::remove(output);
  EXPECT_TRUE(command_exited_with(status, 1)) << stderr_text;
  EXPECT_TRUE(contains(stderr_text, "--progress requires --exhaustive")) << stderr_text;

  const std::string jobs_command = shell_quote(g_waitcheck_tool.string()) +
                                   " . --all-code-objects -j17 > /dev/null 2> " +
                                   shell_quote(output.string());
  status = std::system(jobs_command.c_str());
  stderr_text = read_text_file(output);
  std::filesystem::remove(output);
  EXPECT_TRUE(command_exited_with(status, 1)) << stderr_text;
  EXPECT_TRUE(contains(stderr_text, "invalid job count: 17 (expected 1-16)")) << stderr_text;
}

TEST(RjWaitcheck, SharedParserHandlesHelpCompactJobsAndLiteralPaths) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj-waitcheck-cli-" + std::to_string(getpid())));
  std::filesystem::create_directories(temp_dir.path);
  const auto input = temp_dir.path / "-kernel.hsaco";
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  std::ofstream(input, std::ios::binary)
      .write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  const auto output = temp_dir.path / "out";
  const auto tool = shell_quote(std::filesystem::absolute(g_waitcheck_tool).string());
  auto run = [&](std::string_view args) {
    return std::system(("cd " + shell_quote(temp_dir.path.string()) + " && " + tool + " " +
                        std::string(args) + " > " + shell_quote(output.string()) + " 2>&1")
                           .c_str());
  };
  EXPECT_TRUE(command_exited_with(run("-h"), 0));
  const auto help = read_text_file(output);
  EXPECT_TRUE(contains(help, "--jobs"));
  EXPECT_TRUE(contains(help, "--wave-size"));
  EXPECT_TRUE(
      command_exited_with(run("--target=gfx1200 --kernel-entry=0x0 -j2 -- -kernel.hsaco"), 0));
  EXPECT_TRUE(command_exited_with(run("--jobs=17 -- -kernel.hsaco"), 1));
}

TEST(RjWaitcheck, ExtractsExactElfFromCompressedHipContainer) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj-waitcheck-extract-" + std::to_string(getpid())));
  const auto input = temp_dir.path / "compressed.so";
  const auto extracted = temp_dir.path / "extracted.hsaco";
  const auto output = temp_dir.path / "output.txt";
  const auto code_object = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBF810000u}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto container = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(code_object), 1, true)});
  ASSERT_TRUE(write_binary_file(input, container));

  const std::string tool = shell_quote(g_waitcheck_tool.string());
  const std::string command =
      tool + " " + shell_quote(input.string()) + " --target gfx950 --extract-code-object " +
      shell_quote(extracted.string()) + " > " + shell_quote(output.string()) + " 2>&1";
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 0)) << read_text_file(output);
  EXPECT_EQ(read_text_file(extracted),
            std::string(reinterpret_cast<const char *>(code_object.data()), code_object.size()));

  const std::string alias_command =
      tool + " " + shell_quote(input.string()) + " --target gfx950 --extract-code-object " +
      shell_quote(input.string()) + " > " + shell_quote(output.string()) + " 2>&1";
  EXPECT_TRUE(command_exited_with(std::system(alias_command.c_str()), 2));
  EXPECT_EQ(read_text_file(input),
            std::string(reinterpret_cast<const char *>(container.data()), container.size()));
}

TEST(RjWaitcheck, MixedNativeAndSpirvBundleRetainsNativeKernel) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj-waitcheck-mixed-" + std::to_string(getpid())));
  const auto input = temp_dir.path / "mixed.so";
  const auto output = temp_dir.path / "kernels.jsonl";
  const auto code_object = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"native", {0xBF810000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  const auto container = make_gnu_host_fat_binary(
      {make_compressed_offload_bundle(make_clang_offload_bundle(code_object, true), 1, true)});
  ASSERT_TRUE(write_binary_file(input, container));

  const std::string command = shell_quote(g_waitcheck_tool.string()) + " " +
                              shell_quote(input.string()) + " --target gfx950 --list-kernels > " +
                              shell_quote(output.string()) + " 2>&1";
  EXPECT_TRUE(command_exited_with(std::system(command.c_str()), 0)) << read_text_file(output);
  const std::string rows = read_text_file(output);
  EXPECT_TRUE(contains(rows, "\"kernel_name\":\"native\"")) << rows;
  EXPECT_TRUE(contains(rows, "\"target\":\"gfx950\"")) << rows;
}

TEST(RjWaitcheck, SymbolLessCodeObjectsRemainUnsupported) {
  const TempDir temp_dir(std::filesystem::temp_directory_path() /
                         ("rj-waitcheck-wave-" + std::to_string(getpid())));
  const auto input = temp_dir.path / "symbol-less-gfx1201.hsaco";
  const auto output = temp_dir.path / "output.txt";
  auto load = std::bit_cast<rocjitsu::rdna4::SmemMachineInst>(
      std::array<uint32_t, 2>{0xF4000000u, 0xF8000000u});
  load.sdata = 3;
  load.sbase = 16;
  std::vector<uint32_t> program;
  rocjitsu::waitcheck_test::append_inst(program, load);
  program.insert(program.end(), {0xD6FC0205u, 0x00201208u, 0xBFB00000u});
  ASSERT_TRUE(write_binary_file(input, rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(
                                           program, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201)));

  const auto run = [&](std::string_view arguments) {
    return std::system((shell_quote(g_waitcheck_tool.string()) + " " + shell_quote(input.string()) +
                        " --target gfx1201 " + std::string(arguments) + " > " +
                        shell_quote(output.string()) + " 2>&1")
                           .c_str());
  };
  EXPECT_FALSE(command_succeeded(run(""))) << read_text_file(output);
  EXPECT_TRUE(
      contains(read_text_file(output), "descriptorless code needs an explicit entry offset"));
  EXPECT_FALSE(command_succeeded(run("--wave-size 32"))) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "--wave-size requires --kernel-entry"));
  EXPECT_FALSE(command_succeeded(run("--wave-size 64"))) << read_text_file(output);
  EXPECT_TRUE(contains(read_text_file(output), "--wave-size requires --kernel-entry"));
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: rj_waitcheck_smoke_test <rj_waitcheck>\n";
    return 2;
  }

  g_waitcheck_tool = argv[1];
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
