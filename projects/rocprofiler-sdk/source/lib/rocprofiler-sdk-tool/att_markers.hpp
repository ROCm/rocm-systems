// SPDX-License-Identifier: MIT
#pragma once

#include "lib/output/agent_info.hpp"

#include <sqlite3.h>
#include <string>

namespace rocprofiler::tool::att_markers
{
// Called with the open database for this process, after its capture has finished.
void
write(sqlite3*                db,
      const std::string&      guid,
      const std::string&      suffix,
      const std::string&      directory,
      const agent_info_vec_t& agents);
}  // namespace rocprofiler::tool::att_markers
