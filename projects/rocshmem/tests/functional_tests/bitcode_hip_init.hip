// Minimal HIP kernel whose sole purpose is to embed a device image in the
// rocshmem_bitcode_tests executable.  Without it, the executable has no device
// image and the HIP runtime performs strict ISA matching (including feature
// flags such as sramecc+:xnack-) when hipModuleLoadData is called.  With an
// embedded image the runtime already has an established device context for the
// target arch and is permissive about feature-flag differences in HSACOs loaded
// at runtime — matching the behaviour of rocshmem_functional_tests on develop.
#include <hip/hip_runtime.h>
__global__ void rocshmem_bitcode_tester_device_init() {}
