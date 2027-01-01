/* MIT License
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE. */
PHDRS
{
  rodata PT_LOAD FLAGS(4);
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
  dynamic PT_DYNAMIC FLAGS(6);
  stack PT_GNU_STACK FLAGS(6);
}
SECTIONS
{
  . = 0x1000;
  .hash : { *(.hash) } :rodata
  .gnu.hash : { *(.gnu.hash) } :rodata
  .dynsym : { *(.dynsym) } :rodata
  .dynstr : { *(.dynstr) } :rodata
  .gnu.version : { *(.gnu.version) } :rodata
  .gnu.version_d : { *(.gnu.version_d) } :rodata
  .gnu.version_r : { *(.gnu.version_r) } :rodata
  .rela.dyn : { *(.rela.*) } :rodata
  .rel.dyn : { *(.rel.*) } :rodata
  .note : { *(.note.gnu.*) *(.note.ABI-tag) } :rodata
  .rodata : { *(.rodata*) } :rodata
  .eh_frame_hdr : { *(.eh_frame_hdr) } :rodata
  .eh_frame : { *(.eh_frame) } :rodata
  .gcc_except_table : { *(.gcc_except_table) } :rodata
  . = 0x10000 + ( . & 0xfff );
  .init : { *(.init) } :text
  .plt : { *(.plt) } :text
  .text : { *(.text*) } :text
  .fini : { *(.fini) } :text
  . = 0x20000 + ( . & 0xfff );
  .dynamic : { *(.dynamic) } :data :dynamic
  .preinit_array : { *(.preinit_array) } :data
  .init_array : { *(.init_array) } :data
  .fini_array : { *(.fini_array) } :data
  .data.rel.ro : { *(.data.rel.ro*) } :data
  .got : { *(.got) } :data
  .got.plt : { *(.got.plt) } :data
  .tdata : { *(.tdata*) } :data
  .tbss : { *(.tbss*) } :data
  .data : { *(.data*) } :data
  .bss : { *(.bss*) *(COMMON) } :data
  .note.GNU-stack : { *(.note.GNU-stack) } :stack
}
