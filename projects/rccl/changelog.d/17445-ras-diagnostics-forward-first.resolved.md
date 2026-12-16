* Fixed incomplete RAS reports on short jobs with `NCCL_RUN_RAS_DIAGNOSTICS=1` or `rcclras -D`. Processes forward diagnostics requests before collecting their own results.
