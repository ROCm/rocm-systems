// MIT License
//
// Copyright (c) 2024-2025 ROCm Developer Tools
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <rocprofiler-sdk/fwd.h>

#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/ioctl/ioctl_adapter_types.hpp"
#include "lib/rocprofiler-sdk/pc_sampling/types.hpp"

#include <vector>

namespace rocprofiler
{
namespace pc_sampling
{
namespace ioctl
{
using rocp_pcs_cfgs_vec_t = std::vector<rocprofiler_pc_sampling_configuration_t>;

rocprofiler_status_t
ioctl_query_pcs_configs(const rocprofiler_agent_t* agent, rocp_pcs_cfgs_vec_t& rocp_configs);

rocprofiler_status_t
ioctl_pcs_create(const rocprofiler_agent_t*       agent,
                 rocprofiler_pc_sampling_method_t method,
                 rocprofiler_pc_sampling_unit_t   unit,
                 uint64_t                         interval,
                 uint32_t*                        ioctl_pcs_id);

/**
 * @brief Issue a KFD ioctl through ::ioctl, restarting it while it fails with EINTR or EAGAIN.
 *
 * A negative @p fd (KFD unavailable, see @ref get_kfd_fd) is rejected without calling ::ioctl
 * or printing: errno is set to EBADF and -EBADF is returned.
 *
 * @return 0 on success, otherwise the negated errno of the failure.
 */
int
kfd_ioctl(int fd, unsigned long request, void* arg);

/**
 * @brief Get the process-wide file descriptor for /dev/kfd.
 *
 * The result is computed on the first call and cached for the lifetime of the process; it is
 * never retried. On WSL2/DXG (platform::wsl::is_available()), which does not expose KFD, -1 is
 * cached without opening the device and a single ROCP_INFO message is logged. Elsewhere the device
 * is opened (O_RDWR | O_CLOEXEC); a failed open is reported once through ROCP_WARNING (fatal only
 * for a PC sampling request in ROCPROFILER_CI builds), and -1 is cached. The descriptor is owned by
 * this module and is never closed; callers must not close it.
 *
 * @return The KFD file descriptor, or -1 if KFD is unavailable on WSL2/DXG or opening it failed.
 */
int
get_kfd_fd();

/**
 * @brief Check if PC sampling method is supported on the agent.
 *
 * The function complements the @ref is_pc_sampling_supported function.
 * It introduces a strict check against the PC sampling IOCTL version
 * that tells us whether a certain PC sampling method is safe to be used
 * on the specific device architecture.
 *
 * @param method - PC sampling method to be checked
 * @param agent - The agent to be checked
 * @param pcs_ioctl_version - The PC sampling IOCTL version
 * @return ::rocprofiler_status_t
 * @retval ::ROCPROFILER_STATUS_SUCCESS - The method is supported
 * Other values inform users about the reason why the method is not supported.
 */
rocprofiler_status_t
is_pc_sampling_method_supported(rocprofiler_pc_sampling_method_t method,
                                const rocprofiler_agent_t*       agent,
                                uint32_t                         pcs_ioctl_version);

/**
 * @brief Same as @ref is_pc_sampling_method_supported.
 */
rocprofiler_status_t
is_pc_sampling_method_supported(rocprofiler_ioctl_pc_sampling_method_kind_t ioctl_method,
                                const rocprofiler_agent_t*                  agent,
                                uint32_t                                    pcs_ioctl_version);
}  // namespace ioctl
}  // namespace pc_sampling
}  // namespace rocprofiler
