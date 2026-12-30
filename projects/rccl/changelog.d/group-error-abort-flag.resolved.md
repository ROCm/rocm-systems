* Fixed: a failed `ncclCommWindowRegister` (or other group job) no longer leaves the communicators of the group aborted, which made their later calls fail with `ncclInternalError`.
