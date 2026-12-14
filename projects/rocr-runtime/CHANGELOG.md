# Changelog for ROCr Runtime

## Unreleased

### Changed

- The `ROCR_VISIBLE_DEVICES` reference now describes which GPUs are exposed
  and in what order. It covers decimal, hexadecimal, and octal device
  indices, UUID tokens and unique prefixes, that parsing stops at the first
  out-of-range or invalid index, and that an empty value exposes no GPUs.
  CPU agents are still reported when no GPUs are exposed.
