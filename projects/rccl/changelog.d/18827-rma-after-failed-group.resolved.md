* Fixed a segmentation fault in the next `ncclPutSignal`, `ncclSignal`, or `ncclWaitSignal` call after a group call on the same communicator returned an error, such as `ncclInvalidArgument`.
