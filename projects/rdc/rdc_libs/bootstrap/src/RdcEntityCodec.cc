/*
Copyright (c) 2025 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <rdc/rdc.h>
#include <rdc_lib/RdcEntityCodec.h>

#include <string>

rdc_entity_info_t rdc_get_info_from_entity_index(uint32_t entity_index) {
  rdc_entity_info_t info;
  info.device_type =
      (rdc_device_type_t)((entity_index >> RDC_ENTITY_TYPE_SHIFT) & RDC_ENTITY_TYPE_MASK);
  info.entity_role =
      (rdc_device_role_t)((entity_index >> RDC_ENTITY_ROLE_SHIFT) & RDC_ENTITY_ROLE_MASK);
  info.instance_index = (entity_index >> RDC_ENTITY_INSTANCE_SHIFT) & RDC_ENTITY_INSTANCE_MASK;
  info.device_index = (entity_index >> RDC_ENTITY_DEVICE_SHIFT) & RDC_ENTITY_DEVICE_MASK;
  return info;
}

uint32_t rdc_get_entity_index_from_info(rdc_entity_info_t info) {
  uint32_t entity_index = 0;
  entity_index |= ((info.device_type & RDC_ENTITY_TYPE_MASK) << RDC_ENTITY_TYPE_SHIFT);
  entity_index |= ((info.entity_role & RDC_ENTITY_ROLE_MASK) << RDC_ENTITY_ROLE_SHIFT);
  entity_index |= ((info.instance_index & RDC_ENTITY_INSTANCE_MASK) << RDC_ENTITY_INSTANCE_SHIFT);
  entity_index |= ((info.device_index & RDC_ENTITY_DEVICE_MASK) << RDC_ENTITY_DEVICE_SHIFT);
  return entity_index;
}

namespace {

// The value of digits, a run of ASCII digits, if it is below limit. The digits are added
// one at a time and a value that reaches the limit stops, so a long number cannot overflow
// (std::stoi() threw std::out_of_range for one beyond INT_MAX, which ended the process).
bool parse_index(const std::string& digits, uint32_t limit, uint32_t* value) {
  if (digits.empty()) {
    return false;
  }
  uint32_t v = 0;
  for (const char c : digits) {
    if (c < '0' || c > '9') {
      return false;
    }
    v = v * 10 + static_cast<uint32_t>(c - '0');
    if (v >= limit) {
      return false;
    }
  }
  *value = v;
  return true;
}

// The socket and partition indexes of a GPU ("gS.P") or CPU ("cS.P") partition string.
bool split_partition_string(const char* s, uint32_t* socket, uint32_t* partition) {
  if (s == nullptr || (s[0] != 'g' && s[0] != 'c')) {
    return false;
  }
  const std::string str(s + 1);
  const size_t dot = str.find('.');
  if (dot == std::string::npos) {
    return false;
  }
  return parse_index(str.substr(0, dot), RDC_MAX_NUM_DEVICES, socket) &&
         parse_index(str.substr(dot + 1), RDC_MAX_NUM_PARTITIONS, partition);
}

}  // namespace

bool rdc_is_partition_string(const char* s) {
  uint32_t socket = 0;
  uint32_t partition = 0;
  return split_partition_string(s, &socket, &partition);
}

bool rdc_parse_partition_string(const char* s, uint32_t* socket, uint32_t* partition) {
  if (socket == nullptr || partition == nullptr) {
    return false;
  }
  // The outputs are written only for a valid string.
  uint32_t socket_index = 0;
  uint32_t partition_index = 0;
  if (!split_partition_string(s, &socket_index, &partition_index)) {
    return false;
  }
  *socket = socket_index;
  *partition = partition_index;
  return true;
}
