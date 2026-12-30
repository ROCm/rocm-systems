* Fixed `ncclCommInitAll` crashing with a segmentation fault when called with `ndev = 0`. It now returns `ncclInvalidArgument`, as it already did for a negative `ndev`.
