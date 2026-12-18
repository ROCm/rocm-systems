* Fixed `IB` and `IB-CAST` memory-registration caches losing address order after deregistration, which could register a still-cached range again instead of reusing it.
