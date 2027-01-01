* Fixed: an `ncclCommWindowRegister` with bad arguments on several communicators in one group no longer leaves them aborted, which made their later calls fail with `ncclInternalError`.
