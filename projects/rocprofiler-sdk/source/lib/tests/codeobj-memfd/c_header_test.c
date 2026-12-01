// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include <rocm_codeobj/rcmf_protocol.h>
#include <rocprofiler-sdk-codeobj/memfd.h>

_Static_assert(RCMF_MAX_URI_SIZE == RCMF_WIRE_MAX_URI_SIZE, "public and wire URI caps differ");
_Static_assert(RCMF_FLAG_NO_BYTES == RCMF_WIRE_FLAG_NO_BYTES, "NO_BYTES flag differs");
_Static_assert(RCMF_FLAG_URI_OMITTED == RCMF_WIRE_FLAG_URI_OMITTED, "URI flag differs");
_Static_assert(RCMF_GAP_ARCHIVE == RCMF_WIRE_GAP_ARCHIVE, "archive GAP differs");
_Static_assert(RCMF_GAP_DELIVERY == RCMF_WIRE_GAP_DELIVERY, "delivery GAP differs");
_Static_assert(RCMF_GAP_COLLISION == RCMF_WIRE_GAP_COLLISION, "collision GAP differs");
_Static_assert(RCMF_GAP_URI_OMITTED == RCMF_WIRE_GAP_URI, "URI GAP differs");
_Static_assert(offsetof(rcmf_object_t, reserved) == 124, "reserved offset differs");

int
main(void)
{
    rcmf_wire_header header = {0};
    header.reserved         = 0;
    rcmf_object_t object    = {0};
    object.size             = RCMF_OBJECT_V1_SIZE;
    return object.size == RCMF_OBJECT_V1_SIZE && header.reserved == 0 ? 0 : 1;
}
