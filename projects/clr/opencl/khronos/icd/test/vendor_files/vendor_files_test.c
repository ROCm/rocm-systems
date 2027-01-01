/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/* The loader reads every file in OCL_ICD_VENDORS. Files that name no usable
 * library must be skipped: no read outside the buffer (visible with
 * -fsanitize=address) and no dlopen("") of the main program, which
 * deadlocks the loader. A row that deadlocks is killed by alarm() and fails.
 *
 * The loader enumerates vendors once per process, so each row runs in a
 * child with its own vendors directory.
 */
#define _GNU_SOURCE
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

struct row {
    const char *description;
    const char *contents;
    cl_int expected;
};

static void write_file(const char *path, const char *contents)
{
    FILE *f = fopen(path, "w");
    if (!f) _exit(3);
    fputs(contents, f);
    fclose(f);
}

static int run_row(const struct row *row)
{
    const char *tmp = getenv("TMPDIR");
    char dir[4096];
    char vendors[sizeof(dir) + 1];
    char path[sizeof(dir) + 16];
    int status = 0;

    snprintf(dir, sizeof(dir), "%s/icd_vendor_files_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return -1;
    /* The loader appends file names to OCL_ICD_VENDORS as is. */
    snprintf(vendors, sizeof(vendors), "%s/", dir);
    snprintf(path, sizeof(path), "%sv.icd", vendors);
    write_file(path, row->contents);

    pid_t pid = fork();
    if (pid == 0) {
        cl_uint n = 0;
        alarm(10);
        setenv("OCL_ICD_VENDORS", vendors, 1);
        unsetenv("OCL_ICD_FILENAMES");
        _exit(clGetPlatformIDs(0, NULL, &n) == row->expected && n == 0 ? 0 : 1);
    }
    if (pid > 0) waitpid(pid, &status, 0);
    unlink(path);
    rmdir(dir);
    if (pid < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

int main(void)
{
    static const struct row rows[] = {
        { "empty file",                 "",                    CL_PLATFORM_NOT_FOUND_KHR },
        { "only a newline",             "\n",                  CL_PLATFORM_NOT_FOUND_KHR },
        { "missing library",            "libnonexistent.so",   CL_PLATFORM_NOT_FOUND_KHR },
        { "missing library, newline",   "libnonexistent.so\n", CL_PLATFORM_NOT_FOUND_KHR },
    };
    int failed = 0;

    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        int rc = run_row(&rows[i]);
        printf("%s  %s (child status %d)\n", rc ? "FAIL" : "PASS", rows[i].description, rc);
        failed += rc != 0;
    }
    return failed != 0;
}
