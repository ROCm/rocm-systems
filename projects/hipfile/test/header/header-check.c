/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Compiled as C11, and as C++11 from a copy in the build directory, to
 * check that hipfile.h is valid in both languages (see CMakeLists.txt).
 * hipfile.h is included first to check that it's self-contained.
 */

#include <hipfile.h>

/* Linking hipfile must not raise the language standard (see
 * CMakeLists.txt)
 */
#if defined(__cplusplus)
#if __cplusplus != 201103L
#error "hipfile.h must be compiled as C++11 here; does hipfile export a cxx_std_* requirement?"
#endif
#elif !defined(__STDC_VERSION__) || __STDC_VERSION__ != 201112L
#error "hipfile.h must be compiled as C11 here; does hipfile export a c_std_* requirement?"
#endif

/* A macro is only checked where it's expanded, so this uses every
 * macro hipfile.h defines
 */
int hipfile_header_check_macros[] = {
    HIPFILE_VERSION_MAJOR,
    HIPFILE_VERSION_MINOR,
    HIPFILE_VERSION_PATCH,
    HIPFILE_BASE_ERR,
    HIPFILE_RDMA_REGISTER,
    HIPFILE_RDMA_RELAXED_ORDERING,
    HIPFILE_STREAM_FIXED_BUF_OFFSET,
    HIPFILE_STREAM_FIXED_FILE_OFFSET,
    HIPFILE_STREAM_FIXED_FILE_SIZE,
    HIPFILE_STREAM_PAGE_ALIGNED_INPUTS,
    HIPFILE_STREAM_FLAGS_MASK,
    HIPFILE_MAX_GPUS,
    HIPFILE_GPU_UUID_LEN,
};

/* The function-like macros, which take arguments, so they can't go in
 * the array.
 *
 * op_err is an int, since IS_HIPFILE_ERR() and HIPFILE_ERRSTR() call
 * abs(), which takes an int in C. A hipFileOpError_t is unsigned, so
 * gcc and clang warn that abs() has no effect, and a ssize_t would be
 * truncated.
 *
 * IS_HIP_DRV_ERR() and HIP_DRV_ERR() are also passed *perr, which only
 * compiles if the macros parenthesize their argument, since . binds
 * tighter than unary *.
 */
int hipfile_header_check_function_macros(int op_err, hipFileError_t err, const hipFileError_t *perr);

int
hipfile_header_check_function_macros(int op_err, hipFileError_t err, const hipFileError_t *perr)
{
    return IS_HIPFILE_ERR(op_err) && HIPFILE_ERRSTR(op_err) != NULL && IS_HIP_DRV_ERR(err) &&
           HIP_DRV_ERR(err) != hipSuccess && IS_HIP_DRV_ERR(*perr) && HIP_DRV_ERR(*perr) != hipSuccess;
}
