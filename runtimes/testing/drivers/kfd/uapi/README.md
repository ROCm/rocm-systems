<!-- SPDX-License-Identifier: MIT -->

# Expected KFD userspace interface

The direct-ioctl consumer builds against the shared declarations in
`runtimes/api-headers/include/uapi/linux/kfd_ioctl.h` and its DRM companions
`drm/drm.h` and `drm/drm_mode.h`. It has no thunk-library dependency. General
Linux types and architecture ioctl encoding headers come from the compiler
sysroot. The build record retains hashes of all three shared header inputs.

The test specifies its expected behavior independently of those declarations:
GET_VERSION must report major 1 and minor at least 1, and a repeated query must
overwrite both fields consistently. A header refresh does not change that
expected contract or require the running driver to match the header's entire
minor version. Queue, firmware and other ioctl contracts are not qualified by
this test.

Each completed CTS artifact retains the declarations and expected behavior
from its selected source revision. Running that artifact against a driver
does not consult a candidate runtime's source or headers. Rebuild after a
shared-header change and review the input hashes and expected contract before
using the new artifact for qualification.
