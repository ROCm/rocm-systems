* Fixed a hang in the RMA proxy after 2^32 non-persistent put operations to the same peer. The pending queue was treated as empty when its 32-bit producer index wrapped.
