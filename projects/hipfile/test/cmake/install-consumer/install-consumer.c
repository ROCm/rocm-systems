/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Built against an installed hipFile (see CMakeLists.txt). Fails if the
 * library it runs with isn't the version of the header it was compiled
 * with, which means it found another hipFile's header or library.
 */

#include <hipfile.h>

#include <stdio.h>
#include <stdlib.h>

int
main(void)
{
    unsigned major = 0;
    unsigned minor = 0;
    unsigned patch = 0;

    hipFileError_t status = hipFileGetVersion(&major, &minor, &patch);
    if (status.err != hipFileSuccess) {
        fprintf(stderr, "hipFileGetVersion() failed: %s\n", hipFileGetOpErrorString(status.err));
        return EXIT_FAILURE;
    }

    if (major != HIPFILE_VERSION_MAJOR || minor != HIPFILE_VERSION_MINOR || patch != HIPFILE_VERSION_PATCH) {
        fprintf(stderr, "Header version %d.%d.%d != library version %u.%u.%u\n", HIPFILE_VERSION_MAJOR,
                HIPFILE_VERSION_MINOR, HIPFILE_VERSION_PATCH, major, minor, patch);
        return EXIT_FAILURE;
    }

    printf("hipFile %u.%u.%u\n", major, minor, patch);
    return EXIT_SUCCESS;
}
