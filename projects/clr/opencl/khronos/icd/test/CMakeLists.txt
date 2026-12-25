include_directories (./inc)

add_subdirectory (log)
add_subdirectory (driver_stub)
add_subdirectory (loader_test)
if (NOT WIN32)
    # uses fork(); the vendor-file reader under test is icd_linux.c
    add_subdirectory (vendor_files)
endif ()

add_test (NAME opencl_icd_loader_test COMMAND icd_loader_test)
