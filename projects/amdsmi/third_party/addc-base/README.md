# third_party/addc-base

[addc-base](https://github.com/amd/addc-base) (MIT, AMD-owned) decodes CPER records into AFIDs and
the JSON event report. `libamd_smi` links it statically and calls only its C API (`addc/lib_c.h`).
Pinned version: tag `3.6.0`, commit `4f92ff40ff295eb1db2cdaa146a897e3cec6d0ab`, tree
`e61ba143b2a8d6abdb16c353c51ad1b319f5e510`, with nlohmann/json 3.12.0; provenance in `SOURCE`.

| Path | What |
| --- | --- |
| `upstream/` | The whole upstream tag, unmodified |
| `nlohmann_json/` | nlohmann/json 3.12.0 headers, used only to build addc-base |
| `CMakeLists.txt` | amdsmi's entry point; the only file the build uses |
| `tests/c_smoke.c` | C smoke test of the folded archive (`AMDSMI_ADDC_BUILD_TESTS=ON`) |

`src/CMakeLists.txt` does `add_subdirectory(third_party/addc-base)` and links `amd_smi_addc`: one
static, position-independent archive holding everything addc-base builds. Its only usage
requirement is the C header include directory: no C++20, no nlohmann_json. The entry point always
builds this snapshot (no `find_package`, no download), turns C++20 module scanning off (no
`clang-scan-deps` needed), and checks that the compiler handles `<span>` and `std::views::reverse`
(GCC 10 or Clang 16 and newer). A new archive added upstream is folded in automatically; a target
of another type fails the configure.

addc-base is built against the pinned `nlohmann_json/` headers. If a parent project already
defines `nlohmann_json::nlohmann_json`, the configure stops instead of building against a JSON
version nobody pinned. A parent that wants addc-base to use its own target (for example a
superbuild that supplies nlohmann/json to every component) sets
`-DAMDSMI_ADDC_USE_PARENT_NLOHMANN_JSON=ON`; the configure then prints the include directories
that target brings.

`libamd_smi.so` exports none of addc-base's symbols. A static `libamd_smi` instead installs
`libamd_smi_addc.a` beside it, and the `addc_*` functions in that archive are global: the name
only avoids a file-name collision. An application that links another addc-base should link the
shared library (see "Link AMD SMI statically" in `docs/install/build.md`).

`-DAMDSMI_ADDC_BUILD_TESTS=ON` also builds upstream's own tests and the C smoke test; run them with
`ctest` in `<build>/src/addc-base`.

## Updating

```bash
git fetch https://github.com/amd/addc-base.git <tag>
git rm -rq projects/amdsmi/third_party/addc-base/upstream
git read-tree --prefix=projects/amdsmi/third_party/addc-base/upstream/ -u FETCH_HEAD
```

Then edit `SOURCE` (commit, tag, tree), the pinned version above, and `ADDC_EXPECTED_VERSION` in
`tests/c_smoke.c`. Stage those three files and commit them together with the new `upstream/`, which
`read-tree -u` has already staged. The provenance check reads both `upstream/` and `SOURCE` from
`HEAD`, so run it after the commit; it is the same command CI runs
(`.github/workflows/amdsmi-addc-base.yml`):

```bash
git add projects/amdsmi/third_party/addc-base/SOURCE projects/amdsmi/third_party/addc-base/README.md \
    projects/amdsmi/third_party/addc-base/tests/c_smoke.c
git commit -m "build(amdsmi): update vendored addc-base to <tag>"
projects/amdsmi/tests/addc_base_check/check_addc_base.sh provenance
```

Do not edit `upstream/` by hand; send changes to addc-base.
