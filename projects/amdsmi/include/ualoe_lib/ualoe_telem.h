/*
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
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
 * THE SOFTWARE.
 */
#ifndef UALOE_TELEM_H
#define UALOE_TELEM_H

#include <stdbool.h>

#include "ualoe_lib.h"

#ifdef __GNUC__
#define ADD_OVERFLOW(a, b, res) __builtin_add_overflow((a), (b), (res))
#else
#define ADD_OVERFLOW(a, b, res) (*(res) = (a) + (b), (*(res) < (a) || *(res) < (b)))
#endif

long ualoe_get_page_size(void);
int ualoe_telem_snapshot_validate(const void* buf, size_t mapped_size, bool require_versioned,
                                  bool full_map, size_t* valid_len);
int ualoe_telem_parse(const void* mmap_buf, size_t buf_size, unsigned category_mask,
                      bool require_versioned, ualoe_telemetry_t* telemetry);

#endif /* UALOE_TELEM_H */
