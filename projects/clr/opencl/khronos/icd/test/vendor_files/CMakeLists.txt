# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

add_executable (icd_vendor_files_test vendor_files_test.c)
target_link_libraries (icd_vendor_files_test OpenCL)

add_test (NAME opencl_icd_vendor_files_test COMMAND icd_vendor_files_test)
