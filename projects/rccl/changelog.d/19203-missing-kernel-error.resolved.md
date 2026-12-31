* Fixed a GPU memory access fault when a collective selects a kernel that the build left out (for example a build trimmed with `ONLY_FUNCS`). The call now fails with `ncclInvalidUsage` and a warning.
