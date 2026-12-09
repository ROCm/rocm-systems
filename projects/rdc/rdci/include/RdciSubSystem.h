/*
Copyright (c) 2020 - present Advanced Micro Devices, Inc. All rights reserved.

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
#ifndef RDCI_INCLUDE_RDCISUBSYSTEM_H_
#define RDCI_INCLUDE_RDCISUBSYSTEM_H_

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

class RdciSubSystem {
 public:
  RdciSubSystem();
  virtual void parse_cmd_opts(int argc, char** argv) = 0;
  virtual void connect();

  virtual void process() = 0;
  virtual ~RdciSubSystem();

  bool is_json_output() const;

 protected:
  // The long options --host and --json.
  static constexpr int HOST_OPTIONS = 1000;
  static constexpr int JSON_OPTIONS = 1001;

  // Takes --host, --json or -u; any other option shows the help and throws.
  void parse_common_opt(int opt);
  // optarg as a number; if it is not one, shows the help and throws message.
  int number_arg(const char* message) const;
  virtual void show_help() const = 0;
  // One group of a group list: its id, name and members, as a table row or as a JSON object
  // appended to *json, whose member list is called members_key.
  template <typename Member>
  void list_row(uint32_t id, const char* name, const Member* members, uint32_t count,
                const char* members_key, std::string* json) const {
    if (!is_json_output()) {
      std::cout << id << "\t" << rdc_escape_text(name, false) << "\t\t";
      for (uint32_t j = 0; j < count; j++) {
        std::cout << (j == 0 ? "" : ",") << members[j];
      }
      std::cout << std::endl;
      return;
    }
    *json += "{\"group_id\": \"" + std::to_string(id) + "\", \"group_name\": \"" +
             rdc_escape_text(name, true) + "\", \"" + members_key + "\": [";
    for (uint32_t j = 0; j < count; j++) {
      *json += (j == 0 ? "" : ",") + std::to_string(members[j]);
    }
    *json += "]}";
  }
  void set_json_output(bool is_json);
  std::vector<std::string> split_string(const std::string& s, char delimiter) const;
  void show_common_usage() const;
  rdc_handle_t rdc_handle_;
  std::string ip_port_;

  bool use_auth_;
  std::string config_test_;
  std::string root_ca_;
  std::string client_cert_;
  std::string client_key_;

 private:
  bool is_json_output_;
};

typedef std::shared_ptr<RdciSubSystem> RdciSubSystemPtr;

// "3" for device 3; "g3.1" or "c3.1" for partition 1 of GPU or CPU 3.
std::string entity_to_string(uint32_t entity_index);

}  // namespace rdc
}  // namespace amd

#endif  // RDCI_INCLUDE_RDCISUBSYSTEM_H_
