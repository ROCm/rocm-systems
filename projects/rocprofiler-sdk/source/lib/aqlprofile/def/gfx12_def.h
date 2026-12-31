// MIT License
//
// Copyright (c) 2017-2025 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef _GFX12_DEF_H_
#define _GFX12_DEF_H_

// GFX12 variants. A translation unit selects its variant by defining GFX12_VARIANT *before*
// including this header (e.g. gfx1250_factory.cpp / gfx1251_factory.cpp). Variants that are not
// requested explicitly fall back to GFX12_VARIANT_1200. Each variant has its own
// gfx<variant>_def.h which pulls in the variant-specific register headers.
#define GFX12_VARIANT_1200 0x1200
#define GFX12_VARIANT_1201 0x1201
#define GFX12_VARIANT_1250 0x1250
#define GFX12_VARIANT_1251 0x1251

#if !defined(GFX12_VARIANT)
#    define GFX12_VARIANT GFX12_VARIANT_1200
#endif

#include "lib/aqlprofile/linux/soc24_enum.h"
#include "lib/aqlprofile/util/soc15_common.h"
#include "lib/aqlprofile/util/reg_offsets.h"
#include "lib/aqlprofile/linux/packets/gfx_v12_1_pkt.h"
#include "lib/aqlprofile/gfxip/gfx12/gfx12_block_info.h"
using namespace gfxip::gfx12;

// Variant-specific register headers and namespace selection
#if GFX12_VARIANT == GFX12_VARIANT_1251
#    include "lib/aqlprofile/def/gfx1251_def.h"
#elif GFX12_VARIANT == GFX12_VARIANT_1250
#    include "lib/aqlprofile/def/gfx1250_def.h"
#else
#    include "lib/aqlprofile/def/gfx1200_def.h"
#endif

#include "lib/aqlprofile/gfxip/gfx12/gfx12_primitives.h"
#include "lib/aqlprofile/gfxip/gfx12/gfx12_block_table.h"

#endif  // _GFX12_DEF_H_
