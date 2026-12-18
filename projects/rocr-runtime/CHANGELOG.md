# Changelog for ROCr Runtime

## Unreleased

### Changed

- Documented how `ROCR_VISIBLE_DEVICES` now selects and orders GPUs: supported
  index (decimal, hexadecimal, and octal) and UUID token formats, where parsing
  stops on an invalid token, and that an empty value exposes no GPUs (CPU
  agents are still reported).

### Resolved issues

* Fixed a security issue in the `dma-buf` IPC server. The server now checks
  the connecting process's user ID and rejects a different user by default.
  Set `HSA_ENABLE_IPC_CROSS_USER=1` in the exporting process to allow
  cross-user sharing again, for setups that need it (for example, a root
  launcher with non-root workers). Previously, it served any process that
  connected to it, not just processes owned by the same user. A process
  running as a different user could request and read GPU memory it was never
  given access to. Only the `dma-buf` IPC path is affected; the legacy IPC
  path is unchanged.
* Fixed the `dma-buf` IPC server shutting down after one failed connection,
  which stopped it from serving every other process. A failed connection is
  now skipped instead.
* Fixed `hsa_amd_ipc_memory_attach` becoming unresponsive instead of
  returning an error when the exporter rejected the request or closed the
  connection without sending a descriptor.
