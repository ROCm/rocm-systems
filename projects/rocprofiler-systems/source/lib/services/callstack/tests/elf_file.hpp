// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <string_view>
#include <vector>

#include <elf.h>
#include <unistd.h>

namespace rocprofsys::services::callstack::symbols
{

/// One symbol of an elf_file. The defaults make a global function in the code section.
struct elf_symbol
{
    std::string_view name;
    std::uint64_t    address = 0;
    std::uint64_t    size    = 0;
    unsigned char    bind    = STB_GLOBAL;
    unsigned char    type    = STT_FUNC;
    std::uint16_t    section = 1;      // .text; SHN_UNDEF: defined in another file
    bool             is_old  = false;  // hidden version in .gnu.version
};

/// A shared library with the given symbols and no code. Its destructor deletes the file.
class elf_file
{
public:
    // The code segment. Its address differs from its file offset, as in files from lld.
    static constexpr std::uint64_t k_code_offset  = 0x1000;
    static constexpr std::uint64_t k_code_address = 0x3000;
    static constexpr std::uint64_t k_code_size    = 0x1000;

    explicit elf_file(std::vector<elf_symbol> symbols)
    : m_path{ std::filesystem::path{ ::testing::TempDir() } /
              ("callstack-" + std::to_string(::getpid()) + "-" +
               std::to_string(s_count++) + ".so") }
    {
        // A symbol table has its local symbols first.
        const auto globals = std::ranges::stable_partition(
            symbols, [](const elf_symbol& sym) { return sym.bind == STB_LOCAL; });

        std::string             strings{ k_section_names };
        std::vector<Elf64_Sym>  entries(1);  // the first one stays empty
        std::vector<Elf64_Half> versions(1);
        for(const auto& sym : symbols)
        {
            Elf64_Sym& entry = entries.emplace_back();
            entry.st_name    = static_cast<Elf64_Word>(strings.size());
            entry.st_info = static_cast<unsigned char>(ELF64_ST_INFO(sym.bind, sym.type));
            entry.st_shndx = sym.section;
            entry.st_value = sym.address;
            entry.st_size  = sym.size;
            strings.append(sym.name).push_back('\0');
            versions.push_back(sym.is_old ? k_old_version : k_current_version);
        }
        const auto entries_size = entries.size() * sizeof(Elf64_Sym);
        const auto first_global = entries.size() - globals.size();
        const auto head = make_headers(entries_size, first_global, strings.size());

        std::ofstream file{ m_path, std::ios::binary };
        const auto    write = [&file](const void* data, std::size_t size) {
            file.write(static_cast<const char*>(data),
                          static_cast<std::streamsize>(size));
        };
        write(&head, sizeof(head));
        write(entries.data(), entries_size);
        write(versions.data(), versions.size() * sizeof(Elf64_Half));
        write(strings.data(), strings.size());
    }

    ~elf_file() { std::filesystem::remove(m_path); }

    elf_file(const elf_file&)            = delete;
    elf_file& operator=(const elf_file&) = delete;
    elf_file(elf_file&&)                 = delete;
    elf_file& operator=(elf_file&&)      = delete;

    [[nodiscard]] std::string path() const { return m_path.string(); }

private:
    // The start of the file. The symbol entries, their versions and the strings follow
    // it. .symtab and .dynsym share the entries.
    struct headers
    {
        Elf64_Ehdr file;
        Elf64_Phdr code_segment;
        Elf64_Shdr no_section;
        Elf64_Shdr text;
        Elf64_Shdr symtab;
        Elf64_Shdr dynsym;
        Elf64_Shdr versym;
        Elf64_Shdr strtab;
    };

    static constexpr std::string_view k_section_names{
        "\0.text\0.symtab\0.dynsym\0.gnu.version\0.strtab\0", 44
    };
    static constexpr Elf64_Half k_section_count   = 6;
    static constexpr Elf64_Half k_dynsym_index    = 3;
    static constexpr Elf64_Half k_strtab_index    = 5;
    static constexpr Elf64_Half k_current_version = 2;
    static constexpr Elf64_Half k_old_version     = 0x8003;  // the hidden bit is set

    static headers make_headers(std::uint64_t entries_size, std::uint64_t first_global,
                                std::uint64_t strings_size)
    {
        headers head{};
        std::ranges::copy(std::string_view{ ELFMAG }, head.file.e_ident);
        head.file.e_ident[EI_CLASS]   = ELFCLASS64;
        head.file.e_ident[EI_DATA]    = ELFDATA2LSB;
        head.file.e_ident[EI_VERSION] = EV_CURRENT;
        head.file.e_type              = ET_DYN;
        head.file.e_machine           = EM_X86_64;
        head.file.e_version           = EV_CURRENT;
        head.file.e_ehsize            = sizeof(Elf64_Ehdr);
        head.file.e_phoff             = offsetof(headers, code_segment);
        head.file.e_phentsize         = sizeof(Elf64_Phdr);
        head.file.e_phnum             = 1;
        head.file.e_shoff             = offsetof(headers, no_section);
        head.file.e_shentsize         = sizeof(Elf64_Shdr);
        head.file.e_shnum             = k_section_count;
        head.file.e_shstrndx          = k_strtab_index;

        head.code_segment.p_type   = PT_LOAD;
        head.code_segment.p_flags  = PF_R | PF_X;
        head.code_segment.p_offset = k_code_offset;
        head.code_segment.p_vaddr  = k_code_address;
        head.code_segment.p_filesz = k_code_size;
        head.code_segment.p_memsz  = k_code_size;

        head.text.sh_name   = name_offset(".text");
        head.text.sh_type   = SHT_NOBITS;
        head.text.sh_flags  = SHF_ALLOC | SHF_EXECINSTR;
        head.text.sh_addr   = k_code_address;
        head.text.sh_offset = k_code_offset;
        head.text.sh_size   = k_code_size;

        head.symtab.sh_name    = name_offset(".symtab");
        head.symtab.sh_type    = SHT_SYMTAB;
        head.symtab.sh_offset  = sizeof(headers);
        head.symtab.sh_size    = entries_size;
        head.symtab.sh_link    = k_strtab_index;
        head.symtab.sh_info    = static_cast<Elf64_Word>(first_global);
        head.symtab.sh_entsize = sizeof(Elf64_Sym);

        head.dynsym         = head.symtab;
        head.dynsym.sh_name = name_offset(".dynsym");
        head.dynsym.sh_type = SHT_DYNSYM;

        head.versym.sh_name    = name_offset(".gnu.version");
        head.versym.sh_type    = SHT_GNU_versym;
        head.versym.sh_offset  = head.symtab.sh_offset + entries_size;
        head.versym.sh_size    = entries_size / sizeof(Elf64_Sym) * sizeof(Elf64_Half);
        head.versym.sh_link    = k_dynsym_index;
        head.versym.sh_entsize = sizeof(Elf64_Half);

        head.strtab.sh_name   = name_offset(".strtab");
        head.strtab.sh_type   = SHT_STRTAB;
        head.strtab.sh_offset = head.versym.sh_offset + head.versym.sh_size;
        head.strtab.sh_size   = strings_size;
        return head;
    }

    static constexpr Elf64_Word name_offset(std::string_view section)
    {
        return static_cast<Elf64_Word>(k_section_names.find(section));
    }

    static inline int     s_count = 0;
    std::filesystem::path m_path;
};

}  // namespace rocprofsys::services::callstack::symbols
