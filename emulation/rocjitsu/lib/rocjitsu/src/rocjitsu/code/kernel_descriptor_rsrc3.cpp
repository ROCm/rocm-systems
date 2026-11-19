// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/kernel_descriptor_rsrc3.h"

namespace rocjitsu {

Rsrc3Layout rsrc3_layout(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return Rsrc3Layout::Reserved;
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
    return Rsrc3Layout::Gfx9Accum;
  case rocjitsu::IsaFamily::Rdna1:
  case rocjitsu::IsaFamily::Rdna2:
    return Rsrc3Layout::Gfx10;
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
    return Rsrc3Layout::Gfx11;
  case rocjitsu::IsaFamily::Rdna4:
    return Rsrc3Layout::Gfx120;
  case rocjitsu::IsaFamily::Cdna5:
    return Rsrc3Layout::Gfx125;
  default:
    return Rsrc3Layout::Incompatible;
  }
}

bool rsrc3_layout_has_shared_vgpr_count(Rsrc3Layout layout) {
  return layout == Rsrc3Layout::Gfx10 || layout == Rsrc3Layout::Gfx11;
}

} // namespace rocjitsu
