* On DPX communicators that span more than one host, registered `float32` and `bfloat16` sum AllReduce now takes `AllReduce_Hier2LsaLDST` from 4 MiB instead of 2 MiB.
* Past eight hosts, the hierarchical AllReduce kernels run only when forced.
