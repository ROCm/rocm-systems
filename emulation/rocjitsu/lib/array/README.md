# Host array operations

Link the `rj_array` CMake target and include
[`rj_array/rj_array.h`](include/rj_array/rj_array.h). Pass CPU flags cached
during initialization together with the caller's arrays and their logical
lengths. The header specifies bounds, masking and overlap for each function.

See [rocjitsu/docs/array-design.md](../../docs/array-design.md) for the choice
of operations, storage contracts and performance criteria.

From a rocjitsu build with testing enabled:

```sh
ctest -R '^rj_array\.' --output-on-failure
lib/array/tests/rj_array_benchmark > array.csv
```
