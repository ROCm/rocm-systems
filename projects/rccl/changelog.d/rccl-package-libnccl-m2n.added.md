* `contrib/nccl_m2n` is now built by the RCCL CMake build and shipped in the RCCL package:
`libnccl_m2n.so` in the runtime package, next to `librccl.so`, and `nccl_m2n.h` in the devel
package. It was previously reachable only through the standalone `contrib/nccl_m2n/Makefile.rocm`,
so no ROCm release carried it. `-DBUILD_M2N=OFF` omits it. The staging kernels require wave64, so
it is built for the GFX9 entries of `GPU_TARGETS` only, and skipped with a status message when
there are none.
