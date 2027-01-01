# Change Log for RDC

Full documentation for RDC is available at [ROCm DataCenter Tool User Guide](https://rocm.docs.amd.com/projects/rdc/en/latest/).

## RDC 1.6.0 for ROCm 10.4.0

### Added

- **RDC's test suite reports how long RDC takes to read telemetry from your GPUs**.
  - The new poll latency test in `rdctst` prints the median, 95th percentile and maximum time to read 9 common fields from every GPU, so you can see RDC's run times in your own test environment.

### Changed

- **RDC rejects GPU group and field group names that contain control characters or are not valid UTF-8**.
  - rdci also shows control characters in any text it gets from rdcd as escapes, so that text can no longer send terminal escape sequences to another user's terminal.

- **`rdci policy` sets exactly one condition per command**.
  - A set fails when it gives none or more than one of `-M`, `-T` and `-P`. It kept only one of them, or with `-A` alone sent an undefined condition.

- `rdci diag` reports a check as skipped, instead of passed, when it or one GPU in it compared nothing (a group without GPUs, a group of one GPU for the topology check, a GPU whose sensors cannot be read, processes whose GPUs cannot be read); `rdc_diagnostic_run()`, and `rdc_test_case_run()` in embedded mode, also report a check whose module returned without writing a result as skipped.

- `rdci diag`'s GPU parameters line gives one sentence per GPU (limits in range, or how many crossed), and its per-GPU lines state each crossed limit, for example `Edge temperature 105 is at or above its maximum 100.`

- `rdci diag`'s compute process lines cover only the GPUs of the group, and leave out the process that runs the check (`rdcd`, or the program that embeds RDC), which can stay listed on a GPU after the ROCr diagnostics have used it.

- `rdci diag` cuts a compute process, node topology, GPU parameters, Compute Queue or System memory detail too long to show after a whole sentence, GPU pair or process ID and ends it with "(N more not shown)".

- `rdci diag` skips the Compute Queue and System memory checks on a GPU it cannot match to a GPU that ROCr lists, for example when AMD SMI cannot report the GPU's KFD node or ROCR_VISIBLE_DEVICES hides it, instead of testing whichever GPU ROCr lists in that position.

- `rdci diag`'s Compute Queue and System memory checks no longer spend about 0.75 seconds of CPU time per GPU in an unused timer (more on CPUs with a lower base clock).

- `rdci diag`'s Compute Queue and System memory checks report a GPU, or a part of a check, that they could not run as skipped, with the reason, instead of passed.

- `rdci diag`'s System memory check uses much less GPU memory and time.
  - It allocates and frees up to 64 MiB in each GPU memory pool that allows allocation instead of half of the pool, has the CPU write and read back 8 KiB of each GPU's memory instead of about 2 MB, and reports a pool without free memory as skipped instead of failed.

- **A job lists at most 64 processes**.
  - `rdc.h` documents this limit of `rdc_job_get_stats()`, and rdcd now logs once when a job has more processes.

- `rdc.h` documents field value timestamps (`rdc_field_value.ts`) and the timestamps of `rdc_field_get_value_since()` in milliseconds. It said microseconds.

- rdcd, and programs that embed RDC, log an error, at most once a minute, while the cache holds more than 4,000,000 field samples, at least 1 GB of memory.

- **RDC keeps at most 256 jobs, running or stopped**.
  - A job with a new ID that starts when RDC already keeps 256 jobs removes the job that stopped first, and `rdc_job_get_stats()` returns `RDC_ST_NOT_FOUND` for it. If no job has stopped, a start on a group whose job fields are not watched first stops the running job, started first, whose GPU group was destroyed or runs a later job, and that job makes room (it stays stopped if the start then fails); if there is none, `rdc_job_start_stats()` returns `RDC_ST_MAX_LIMIT`. A start that fails removes no other job. Every job used to stay in memory until `rdc_job_remove()` or `rdc_job_remove_all()` removed it.

- **`rdci health -c` reports a health check that did not complete instead of passing it**.
  - A watched component whose check cannot read the GPU, for example one that the GPU does not support, gets a Warning with the new code `RDC_FR_HEALTH_CHECK_NOT_RUN`.
  - When the incidents fill the report (64 of them), `rdci health -c` shows them before its error. Before, it showed only the error.

- RDC stops listening for a GPU's process start and end events once no job or watch on that GPU uses them. Before, they stayed enabled after a job stopped.

- **The RDC job and group calls reject IDs and names that do not fit their buffers.** `rdc_job_start_stats()`, `rdc_job_get_stats()`, `rdc_job_stop_stats()` and `rdc_job_remove()` return `RDC_ST_BAD_PARAMETER` for a job ID of 64 bytes or more or with a control character, and `rdc_group_gpu_create()` and `rdc_group_field_create()` for a name of 256 bytes or more or with a control character; `rdcd` rejects the same, and IDs or names with a NUL inside, from any gRPC client.
  - The job ID parameter is a `char[64]`, but RDC accepted longer job IDs and stored them whole, and cut longer names. `rdci stats` with such a job ID, and `rdci group -c` and `rdci fieldgroup -c` with such a name, now fail.

- **RDC client calls to `rdcd` fail with `RDC_ST_CLIENT_ERROR` after 120 seconds**, or 30 minutes for `rdc_diagnostic_run()`, instead of waiting forever for an `rdcd` that does not answer. `rdc_test_case_run()`, which runs a test for as long as its configuration sets, and the stream of a policy registration have no deadline.
  - `rdcd` can still complete a call after the call failed at its deadline, and keeps running a diagnostic, which holds one of the two places for diagnostics, until it ends; meanwhile a new diagnostic can fail with `RDC_ST_MAX_LIMIT`.

- **`rdc_get_num_partition()` returns 1 for each GPU that RDC lists in a partition mode such as DPX or CPX**, so programs that add the partitions of every listed GPU, such as dynolog, no longer fail. `RDC_FI_GPU_PARTITION_COUNT` still reports how many partitions the GPU is split into.
  - With this `rdcd`, an `rdci` from ROCm 10.1 or 10.2 rejects `rdci dmon -i gS.P` for P above 0 and shows no partitions in `rdci discovery -i`.

- **`rdc_instance_profile_get()` returns different errors for a resource type it cannot report**.
  - A value that is not a resource type returns `RDC_ST_BAD_PARAMETER` instead of `RDC_ST_NOT_SUPPORTED`, and a type that the GPU's partition profile does not list returns `RDC_ST_NOT_SUPPORTED` instead of `RDC_ST_UNKNOWN_ERROR`.

### Resolved Issues

- **A clock limit that a GPU rejects no longer makes the later limits of the other clock on that GPU fail**.
  - When the group already had a clock limit, a later `rdc_config_set()` of the other clock's limit on that GPU returned `RDC_ST_UNKNOWN_ERROR` until a valid limit of the rejected clock or `rdc_config_clear()` replaced the rejected value.

- **A GPU reset policy resets a GPU once per violation**.
  - A policy with the GPU reset action (`rdci policy -A 1`) reset the GPU at every policy check, twice a second, while its condition was met, which could leave the GPUs wedged. RDC now resets the GPU again only after the condition clears or the policy is set again, and resets an XGMI hive once. The callback reports the reset once, and RDC waits 5 seconds after a reset before it checks the next GPU of any group, so GPUs that need a reset at the same time are reset 5 seconds apart.

- **Deleting policies and destroying GPU groups frees their policy data**.
  - `rdcd` and processes that embed RDC kept memory for each GPU group whose policies were deleted or that was destroyed. `rdc_policy_get()` now returns `RDC_ST_NOT_FOUND` for such a group.

- **A partition instance index such as `g0.1` reports the name, IDs, UUID and compute unit count of the GPU index of the same partition**.
  - `rdc_device_get_attributes()` returned `RDC_ST_SMI_ERROR` for it, and these fields read as errors.

- **RDC no longer keeps the field watches of destroyed groups**.
  - `rdcd` and processes that embed RDC grew with every field watch of a GPU group or field group destroyed while watched. `rdc_field_unwatch()` of a group that does not exist, also one never created, now returns `RDC_ST_OK` (it could return `RDC_ST_NOT_FOUND`), and `rdc_field_watch()` of a destroyed group returns `RDC_ST_GROUP_NOT_FOUND` or `RDC_ST_FLDGROUP_NOT_FOUND` (was `RDC_ST_CONFLICT`).

- **`RDC_FI_GPU_MEMORY_TOTAL` of partition instance 0, such as `g0.0`, reports the total that AMD SMI reports for that partition**, as the GPU index of the same partition does. It was divided by the partition count.

- **Updates read the throttle data of each GPU once for all its throttle health fields**.
  - Each throttle health field read it on its own, about 100 ms per read. With the 12 throttle health fields watched on 4 MI300A GPUs, an update took about 4.9 s, so the other watched fields missed their update frequency; it now takes about 0.4 s.

- **`rdci diag` runs its Compute Queue and System memory checks on gfx11 and gfx12 GPUs**, such as the Radeon RX 7000 and 9000 series and the Radeon AI PRO R9700.
  - RDC shipped no GPU kernels for these GPUs, so both checks were skipped and `rdc_diagnostic_run()` and `rdc_test_case_run()` still returned `RDC_ST_OK`.

- **`rdc_instance_profile_get()` reports a partition's DMA and JPEG engines**. It returned `RDC_ST_NOT_SUPPORTED` for `RDC_ACCELERATOR_DMA` and `RDC_ACCELERATOR_JPEG`.

- **`rdc_test_case_run()` returns `RDC_ST_BAD_PARAMETER` for a configuration above 1 MiB (`RDC_MAX_DIAG_CONFIG_SIZE`)**, in both modes.
  - Through `rdcd`, a configuration of 2 GiB or more crashed the calling program, and one above about 4 MiB failed with `RDC_ST_CLIENT_ERROR`.

- **`rdc_group_gpu_add()` accepts partition instance 0 of a GPU with one partition**, such as `g0.0` of a GPU in SPX mode or of a GPU that cannot be partitioned. It returned `RDC_ST_BAD_PARAMETER`.

- **The `max_keep_samples` and `max_keep_age` limits of `rdc_field_watch()` apply to each new sample and each read.**
  - RDC applied them about once a second, so a field read ten times a second kept up to 15 samples for a limit of 5, and `rdc_field_get_value_since()` returned samples up to a second older than `max_keep_age`.

- **`rdc_device_topology_get()` with a partition instance index, such as `g0.0`, reports the GPU's own entry as unknown**, as it does with a GPU index.
  - It reported a link from the GPU to itself, with weight 0, 0 hops and peer-to-peer access.

- **`rdc_start_embedded()` and `rdc_stop_embedded()` can be called from several threads at the same time.**
  - A program whose threads each started and stopped their own embedded handle crashed, often within a few hundred calls.

- **`rdc_connect()` and `rdc_start_embedded()` no longer fail with `RDC_ST_FAIL_LOAD_MODULE` while another thread calls `rdc_shutdown()`**.

- **C API calls check more of their arguments**. `get_field_id_from_name()` returns `RDC_FI_INVALID` for a NULL name instead of crashing. `rdc_is_partition_string()` and `rdc_parse_partition_string()` return `false` for an out-of-range socket or partition number, even if it is too large to convert. Such numbers could crash the process, as could a NULL output to `rdc_parse_partition_string()`, which now returns `false`.
  - `rdc_field_watch()` returns `RDC_ST_BAD_PARAMETER` for a `max_keep_age` that is NaN, infinite or negative; it accepted those values. `rdc_policy_register()` returns `RDC_ST_BAD_PARAMETER` for a NULL callback. Embedded mode accepted the callback and skipped notifications; a client connected to `rdcd` could crash on its first notification.
  - `rdc_group_field_create()` through `rdcd` returns `RDC_ST_MAX_LIMIT` for more than 128 field IDs, as in embedded mode, without reading them; it returned `RDC_ST_CLIENT_ERROR`.

- **RDC removes `HSA_TOOLS_LIB`, which breaks rocprofiler-sdk, once when the RDC library loads instead of at every embedded handle start.**
  - Other threads of the program that read the environment while a handle started could miss a variable. A value that the program sets after the RDC library has loaded is kept.

- **Watching fields, and starting or stopping jobs and health watches, no longer wait for a read of slow fields**.
  - With slow fields watched, such as the throttle health fields, each `rdc_field_watch()`, `rdc_field_unwatch()`, job and health call waited for the read in progress, up to several seconds.

- **`rdc_diagnostic_run()` refuses a level or a configuration that it cannot run**. It returns `RDC_ST_BAD_PARAMETER` for a level other than short, medium and long, and `RDC_ST_NOT_SUPPORTED` for a custom configuration. It returned `RDC_ST_OK` and ran no test, or the short run.

- **The diagnostic calls treat their configuration and progress callback the same way through rdcd as in embedded mode**. Through rdcd, they read at most `config_size` bytes of the configuration, and pass progress messages to the callback instead of printing them. A callback with a NULL cookie is called.

- `rdci dmon -e` and `rdci fieldgroup -f` check a numeric field ID before they use it.
  - An ID that RDC does not know fails with `RDC_ST_BAD_PARAMETER` ("Field <ID> is not supported"); `rdci fieldgroup` ended with "Unhandled exception." for an ID above 2147483647. `rdci fieldgroup -g` adds the IDs before the unknown one.

- `rdcd`, and the RDC libraries, check a field ID that a caller passes as a number before they use it as an `rdc_field_t`.
  - An ID that RDC does not know still returns `RDC_ST_NOT_SUPPORTED`, without loading it as an `rdc_field_t`, which is undefined behavior for a value that the enum does not define.

- `rdci config -m` sets the memory clock limit instead of failing, and `rdci config` accepts `--host`.

- rdcd, and processes that embed RDC, no longer crash when a policy with an undefined condition type or action is set.

- `rdci --json` output stays valid when text from rdcd contains quotes or backslashes.

- `rdci policy`, `rdci config`, `rdci dmon` and `rdci discovery -v` exit with an error code when the request fails, instead of printing nothing or a success message and exiting with 0.
  - `rdci policy --get` and `rdci config --get` on a group without a policy or a configuration print only that (with `--json`, an empty `config_list`) and exit with 0.

- `rdci dmon` separates its columns, reports the events of every GPU, and no longer prints GPU indexes without values when it watches only event fields.

- `rdci discovery -i` shows each partition once, with an ID that RDC accepts.
  - It listed each socket's partitions under every GPU index, with IDs that pointed at other GPUs or at none; in `--json` output, each GPU index's `partitions` list now holds only its own partition.

- `rdci discovery -i` shows N/A instead of 0 for an XCC or decoder count that it cannot get.

- `rdci diag -c` no longer prints two debug lines.

- rdcd logs a diagnostic client that goes away once, at debug level, instead of an error for each progress line.

- `rdci policy --help` and `rdci topo --help` print their help and exit successfully, and the topo help lists the options `rdci topo` accepts.

- A failed counter sample of a GPU no longer gives its profiling fields the values of an earlier read, which could be another GPU's or another field's. The fields keep their last good value until it ages out.

- The profiling FLOPS percent fields (`RDC_FI_PROF_EVAL_FLOPS_16_PERCENT`, `RDC_FI_PROF_EVAL_FLOPS_32_PERCENT` and `RDC_FI_PROF_EVAL_FLOPS_64_PERCENT`) have no value on a GPU that reports no SIMD per compute unit, instead of 0.

- `rdcd` no longer crashes at its first read of a profiling field when the profiler finds no GPU, and a profiler that fails to start fails each profiling field instead of stopping the updates of every field.

- A profiler module, `librdc_rocp.so`, that needs a function the installed RDC does not have, such as a module from another RDC build, now fails to load with an error in the log, instead of stopping `rdcd` when it first calls that function.

- **`rdc_health_set()` clears the health watch when it gets no component, and refuses a mask with a bit that names no component**. It refused 0, which `rdc.h` documents as the way to clear the watch. A mask with a bit that names no component, such as `0xFFFFFFFF` for every component, was accepted: next to a known bit, the unknown bits were kept and reported by `rdc_health_get()`; without one, the call cleared the existing watch and failed. Such a mask now returns `RDC_ST_BAD_PARAMETER` and leaves the watch as it was, so a caller that passed one must pass the `RDC_HEALTH_WATCH_*` values it wants instead.

- `rdci health --clear` and `rdci health -s` drop the earlier health watch of a group even when its field watch cannot stop, and a failed `rdci health -s` leaves nothing behind. Before, rdcd kept their field groups, and `rdci health -s` kept the old components.

- `rdci health -c` no longer reports huge numbers of PCIe replays, throttling events or retired pages after a GPU counter restarts, for example after a GPU reset.

- `rdci health -c` checks each memory count of a GPU on its own. A pending page count or retired page limit that could not be read, such as the limit when debugfs is not available, also hid the retired page incidents of that GPU.

- **`rdci health -c` checks XGMI on AMD Instinct MI300 series and later GPUs**.
  - These GPUs do not report `RDC_HEALTH_XGMI_ERROR`, so the check did not complete. It now fails when the GPU counts uncorrectable XGMI errors (`RDC_FI_ECC_XGMI_WAFL_UE`). Reading that count does not clear it, so the failure stays in later checks.

- `rdcd` no longer logs errors every second for the fields of a health watch that a GPU does not support, or that `rdcd` has no permission to read. With `RDC_LOG=INFO` it still logs each failed read.

- A health check completes once its counter can be read, when the first read of `rdci health -s` failed. It did not complete until `rdci health -s` ran again.

- `rdc_link_status_get()` and `rdci link` report no XGMI links for a GPU for which AMD SMI has no link state, such as a GPU without XGMI. They reported, for each GPU, one disabled XGMI link per GPU of the machine.

- `RDC_FI_GPU_MEMORY_MAX_BANDWIDTH`, `RDC_FI_GPU_MEMORY_CUR_BANDWIDTH`, `RDC_FI_GFX_ACTIVITY_ACC`, `RDC_FI_MEM_ACTIVITY_ACC` and `RDC_HEALTH_PCIE_REPLAY_COUNT` are N/A on GPUs that do not report them, such as AMD Radeon GPUs, and AMD Instinct MI210 GPUs for the two memory bandwidths and the PCIe replay count. They reported -1 or 4294967295, and the current bandwidth was the memory activity times 2^64 - 1.
  - `RDC_FI_ACCUMULATION_COUNTER` and the PCIe NAK and recovery counters are N/A, instead of 4294967295, on a GPU whose metrics have these fields but do not fill them.
  - A PCIe health watch (`rdci health -s p`) on such a GPU reads the replay count as unavailable. It read -1, which never changed, so the PCIe check always passed. Now `rdci health -c` reports that the PCIe check of that GPU did not complete.

- `RDC_FI_OAM_ID` is N/A for a GPU or GPU partition that has no OAM ID, such as a partition other than the first of its GPU, instead of 4294967295.

- With `RDC_BULK_FETCH_ENABLED=true`, a failed read of one GPU's metrics no longer stops the bulk fetch of every GPU until RDC restarts; the fields of that GPU are read one by one for that update. A partition's `RDC_FI_GPU_CLOCK` and `RDC_FI_GPU_UTIL` are no longer the whole GPU's when the bulk fetch is enabled.

- When a GPU's partition count cannot be read, so that the GPU counts as one partition, the partitions past the first are N/A for every field, as they were for `RDC_FI_GPU_CLOCK`. Their memory and activity fields reported values.
  - With `RDC_BULK_FETCH_ENABLED=true`, the bulk fetch still reads their temperatures and power, as it does for every partition.

- `RDC_FI_PCIE_TX` and `RDC_FI_PCIE_RX` are read again a second after a failed read, instead of staying N/A for 30 seconds.

- **`rdc_device_get_attributes()` reports the device ID, the number of compute units and the target graphics version**. These fields were always 0.
  - `RDC_FI_DEV_ID` is N/A when AMD SMI cannot read the device ID, instead of AMD SMI's "not available" value.

- **The Python binding's structures and field IDs match `rdc.h`**.
  - `rdc_job_get_stats()` and `rdc_device_get_attributes()` no longer write past the binding's structures, and Python gets correct job statistics. CPU field IDs no longer name other fields; earlier names remain as aliases, except the four that have no RDC field, such as `RDC_FI_CPU_CORE_ENERGY`, which are removed.

- `rdc_instance_profile_get()` sets the profile's `resource_type` to the resource asked for. It left whatever the caller's structure held.

- RDC's log reports a field that fails to read with its AMD SMI status, and with the RDC status converted once, as `rdc.h` now documents for `rdc_field_value.status`. Some lines printed an RDC status as an AMD SMI one, or a status converted twice.

- A counter that RDC starts for an XGMI event field (`RDC_EVNT_XGMI_*`) is released when it fails to start or to stop, instead of staying open until RDC exits.

- The REST API's `DELETE /rdc/query_criteria/<query_id>` stops watching that query's fields and deletes its groups. Deleted queries kept their groups, so after 64 queries had been created, creating another failed until the REST API restarted.

- The collectd plugin uses its `max_keep_age` and `max_keep_samples` options. It ignored them and kept up to 3600 seconds and 1000 samples of each field.

- `rdcd` no longer sends uninitialized memory, or memory past a buffer, in its replies when the RDC library returns less than a reply holds: device names, component versions, group and field group information, field values, job statistics, policies, health checks, topology, link status and diagnostic results. It sends counts no larger than the entries it sends, and strings no longer than their buffers.

- `rdc_field_get_latest_value()` and `rdc_field_get_value_since()` set the `status` of the value they return, and `rdc_field_get_value_since()` returns all of a `BLOB` value instead of its first 8 bytes. Through `rdcd`, a string or `BLOB` value since a time is sent without its trailing spaces and without a NUL in place of the first of them.

- With `rdcd`, `rdc_device_topology_get()`, `rdc_link_status_get()`, `rdc_health_check()`, `rdc_diagnostic_run()` and `rdc_test_case_run()` no longer report more GPUs, links, incidents or results than `rdcd` sent, which made them read past the end of its reply. A reply with more entries than the C API holds returns `RDC_ST_BAD_PARAMETER` and changes nothing.
  - `rdc_diagnostic_run()` and `rdc_test_case_run()` return `RDC_ST_CLIENT_ERROR`, instead of `RDC_ST_OK` with nothing written, when `rdcd` ends a run without its results, as an `rdcd` of an earlier release does for a diagnostic that it cannot run.

- With `rdcd`, `rdc_field_get_latest_value()` and `rdc_field_get_value_since()` return `RDC_ST_CLIENT_ERROR` for a value of a type RDC does not have, and `rdc_get_num_partition()` for a partition count that does not fit, instead of an unset or cut value.

- `rdc_policy_get()` with NULL `policies` returns `RDC_ST_BAD_PARAMETER`. It crashed when the group had a policy.

- With `rdcd`, `rdc_group_field_get_info()` returns `RDC_FI_INVALID` for a field that the client does not know, such as one that a newer `rdcd` added.
  - `rdci fieldgroup -i` and `-l` show such a field as 0, and `rdci dmon -f` shows it as `INVALID` with `N/A` values.

- With `rdcd`, `rdc_field_get_latest_value()` and `rdc_field_get_value_since()` return `RDC_ST_CLIENT_ERROR` for a value of another field than the one requested.

- `rdc_job_get_stats()` reports how many PCIe link recoveries, NAKs sent and NAKs received a job's GPUs counted while it ran. It always reported 0, as it still does for GPUs that do not report these counts.

- **RDC drops the configuration settings of a destroyed GPU group**. `rdc_config_get()` or `rdc_config_clear()` returns `RDC_ST_GROUP_NOT_FOUND` if it finds and drops the group's cached settings. If another call or the settings monitor has already dropped them, get returns `RDC_ST_NOT_FOUND` and clear returns `RDC_ST_OK`. Previously, get reported the settings as set, and clear failed and kept them.
  - `rdc_config_get()` sets `total_settings` to 0 when it fails. It left the caller's value. A NULL settings pointer now returns `RDC_ST_BAD_PARAMETER`, not `RDC_ST_INVALID_HANDLER`.

- `rdc_device_get_attributes()`, `rdc_device_topology_get()`, `rdc_get_num_partition()`, `rdc_instance_profile_get()` and `rdc_group_gpu_add()` return `RDC_ST_NOT_FOUND` for an index that names no GPU or GPU partition, such as a partition the GPU does not have, an index past the last GPU, one with unused bits set, or a CPU entity in a build without CPU support. The first three returned GPU 0's data for many such indexes, `rdc_group_gpu_add()` added them, and some calls returned `RDC_ST_UNKNOWN_ERROR`.
  - `rdc_get_num_partition()`, `rdc_instance_profile_get()` and `rdc_group_gpu_add()` return the RDC status that matches an AMD SMI failure, such as `RDC_ST_PERM_ERROR` when only root may read the partition profiles. They returned `RDC_ST_UNKNOWN_ERROR`.

- Entity indexes have the 11-bit device and instance fields that `rdc.h` documents. A device or instance of 1024 or more was encoded as a lower one.

- An idle `rdcd`, or RDC in embedded mode, no longer checks for field updates every millisecond.

- `rdc_shutdown()` before `rdc_stop_embedded()` no longer crashes the process.

- `rdc_start_embedded()` and `rdc_connect()` return `RDC_ST_FAIL_LOAD_MODULE` when `librdc.so` or `librdc_client.so` comes from another RDC build and needs a function that is missing, instead of stopping the process when it first calls that function.

- **`rdc_connect()` no longer connects without encryption when it is given only part of a TLS setup**. With one or two of `root_ca`, `client_cert` and `client_key`, it returns `RDC_ST_BAD_PARAMETER`; it used a plain text channel.

- `rdc_start_embedded()` and `rdc_connect()` return `RDC_ST_BAD_PARAMETER` for a NULL handle pointer, `rdc_connect()` also for a NULL address, and `rdc_start_embedded()` for an operation mode other than `RDC_OPERATION_MODE_AUTO` and `RDC_OPERATION_MODE_MANUAL`. They returned `RDC_ST_FAIL_LOAD_MODULE`, and `rdc_start_embedded()` ran any other mode as `RDC_OPERATION_MODE_MANUAL`.

- `rdcd` and RDC in embedded mode no longer crash when several clients or threads ask for background field updates at the same time, or start the first diagnostics at the same time.

- `rdci dmon` no longer hangs when it watches a GPU event and a GPU sends two events of that kind at once. RDC now gives every GPU event its own timestamp.

- `rdcd` no longer drops every GPU event read in one poll when one of them comes from a GPU that RDC does not list. It skips that event.

- RDC skips GPU events of a kind it does not know, instead of recording them as field 0. With assertions enabled, `rdcd` aborted.

- Watching a GPU event field, or starting a job, on several GPUs no longer stops at the first GPU whose AMD SMI handle lookup, capability or event mask write fails. RDC enables the events on the other GPUs.

- Watching a GPU event field, for example with `rdci dmon -e 2000`, no longer replaces the GPU events that other watches and running jobs on that GPU use, such as the process start and end events that job statistics record, and ending the watch no longer stops them. After AMD SMI fails to stop a GPU's event notification, the next watch of the same events gets them.

- A job start that fails, for example on a GPU group that runs another job, no longer leaves a running job behind. Its job ID returned `RDC_ST_ALREADY_EXIST` until the job was removed, and stopping it stopped the stats of the group's other job. A start that failed to set up process events, whose job kept collecting stats although `rdc_job_start_stats()` returned the error, no longer leaves a job either.

- `rdc_job_get_stats()` returns `RDC_ST_NOT_FOUND` for a job whose start is still under way, and a call that fails leaves `p_job_info` as it was. It could return `RDC_ST_OK` and empty statistics for a job whose start then failed, and in embedded mode a failed call cleared `p_job_info`.

- `rdc_job_remove()` and `rdc_job_remove_all()` now free the ID of a job that cannot stop, for example after a client unwatched the job fields of its group. Starting a job with that ID returned `RDC_ST_ALREADY_EXIST`.

- Two `rdc_job_start_stats()` calls with the same job ID at the same time no longer both succeed. One of the two GPU groups then kept a watch that failed its later jobs with `RDC_ST_CONFLICT`.

- A GPU that cannot count `RDC_FI_PROF_SIMD_UTILIZATION`, such as an AMD Instinct MI450 series GPU, no longer samples its other profiler fields for 500 ms when that field is watched. They use the 100 ms window, as when it is not watched, so raw counts such as `RDC_FI_PROF_ACTIVE_CYCLES` and `RDC_FI_PROF_ELAPSED_CYCLES` of such a GPU cover 100 ms instead of 500 ms.

- The node topology diagnostic names the GPUs of each pair by index.

- The GPU parameters diagnostic reports each GPU's messages under that GPU and compares the critical voltage limits.

- The compute process diagnostic finds the GPUs of each process: it asked AMD SMI for them with a NULL list, which current AMD SMI versions reject, so it passed while processes ran; it also retries when processes start while it reads the list.

- `rdcd` and `rdci` no longer need about 7 MB of stack per diagnostic run.

- `rdci diag` no longer shows the results of an earlier run for a check that did not run.

- `rdcd` no longer logs an error for each diagnostic run with a custom configuration.

- `get_field_id_from_name()` accepts the field names that `field_id_string()` returns, such as `GPU_TEMP`, as well as enum names such as `RDC_FI_GPU_TEMP`. It accepted only the enum names.

- `rdc_group_gpu_create()` returns `RDC_ST_BAD_PARAMETER`, and creates no group, for a group type other than `RDC_GROUP_DEFAULT` and `RDC_GROUP_EMPTY`. It created a group of all GPUs.

- RDC's own field group of job statistics no longer takes one of the 64 field groups (`RDC_MAX_NUM_FIELD_GROUPS`), so users could create only 63. `rdc_group_field_add_field()` refuses it; it could add fields to it, which every later job then watched. The field group of a health watch (`rdc_health_set()`) still takes one of the 64.

- Calls that get a NULL pointer argument return `RDC_ST_BAD_PARAMETER` instead of `RDC_ST_INVALID_HANDLER`, which names a bad handle, for example `rdc_group_gpu_get_info()` without a place for the group information. `rdc_device_topology_get()` and `rdc_link_status_get()` with `rdcd` return it too for a NULL `results`, and `rdc_device_get_all()`, `rdc_group_get_all_ids()` and `rdc_group_field_get_all_ids()` for a NULL list, instead of crashing the program.

- `get_rocm_path()` returns the parent of the directory of the first mapped file whose path contains the search string, as `rdc.h` documents. For a string that does not start the file name, such as `rdc_bootstrap`, it returned a path that did not exist or the wrong directory, and for text in no path, such as `r-xp`, it returned `..`.

- Watches of a destroyed GPU group or field group no longer make every later unwatch fail: `rdci stats -x` and `rdci health --clear` failed with "Group not found", and `rdci dmon` left its fields being read after it ended. RDC also stops reading the fields of the destroyed group.

- Two jobs, or two health watches, on GPU groups that share a GPU both get that GPU's samples. Only one of them did, so `rdci stats -j` showed no samples for that GPU in the other job.

- `rdci stats -j` no longer reports a huge energy after a power sample with an earlier timestamp or a negative power reading, and no longer drops energy below one joule per sample, which made it 0 at low power or short update intervals.

- Job stats no longer list a process with ID 0 for a process event that names no process.

- rdcd no longer keeps every GPU event in its cache for as long as it runs. It now caches an event only while a watch holds its field, within that watch's `max_keep_samples` and `max_keep_age`.
  - To read the events of a field with `rdc_field_get_latest_value()` or `rdc_field_get_value_since()`, watch the field first. `rdci dmon` still shows every event, also a burst of more than 10 in one interval.

- A loop over `rdc_field_get_value_since()` no longer gets the same sample again and again when two samples of a field share a millisecond; it now gets each sample of the field once.

- `rdci config --set` no longer reports success when the setting is rejected.
  - An empty group, an unknown setting type, a power limit too large to apply and a clock limit of 0 or above 4294967295 MHz are rejected, and when one GPU of the group rejects a setting, the GPUs that already took it get their previous setting back. A clock limit that is put back keeps the group's limit of the other clock, and a GPU that rejects a clock limit goes back to the automatic performance level when the group has no clock limit.

- `rdci config --clear` no longer stops at the first GPU it cannot reset. It resets the other GPUs of the group and reports the failure, and now also puts a GPU whose clock limit was its top frequency back to the automatic performance level.

- `rdcd` now restores a configured clock limit that a GPU lost even when it cannot read that GPU's power cap.

- `rdcd` no longer stops unexpectedly when configuration settings are set and cleared at the same time.

- `RDC_FI_PROF_EVAL_FLOPS_16_PERCENT`, `RDC_FI_PROF_EVAL_FLOPS_32_PERCENT`, `RDC_FI_PROF_EVAL_FLOPS_64_PERCENT`, and `RDC_FI_PROF_OCC_ELAPSED` no longer read close to 0 on a busy GPU. The FLOPS fields report a ratio to the peak of an MI200 or MI300 series GPU, where 1.0 is the peak, as in ROCm 6.3.3; ROCm 7.1 and 7.2 reported up to about 100 times that ratio.
  - `RDC_FI_PROF_OCC_ELAPSED` reports the mean occupancy per active CU scaled by the fraction of the elapsed cycles the GPU was active, so it equals `RDC_FI_PROF_OCC_PER_ACTIVE_CU` on a GPU that is busy the whole time.

- Profiler fields of later GPUs and GPU partitions no longer go missing before they are `max_keep_age` old. Each value now carries the time its GPU was sampled.

- `rdci diag`'s Compute Queue and System memory checks run on the GPU each result names, report a result and a line for each GPU, and name each GPU in their progress lines.

- `rdci diag` reports correct per-GPU results for groups with GPU partitions.

- `rdcd` no longer stops when a Compute Queue or System memory check fails to clean up.

- `rdci diag`'s Compute Queue and System memory checks no longer clear the `HSA_ENABLE_INTERRUPT` environment variable of the process that runs them.

- Fixed memory-safety issues in `rdci diag`'s Compute Queue and System memory checks.

- `rdci diag`'s Compute Queue check fails a GPU whose kernel returns a wrong search result; before, it reported such a run as passed.

- A diagnostic GPU kernel or memory copy that does not finish in 10 seconds fails its GPU's check instead of holding the diagnostic run, and a diagnostic queue that cannot be destroyed fails its GPU's check, where its failure was ignored.
  - Until the process that runs them (`rdcd`, or a program that embeds RDC) restarts, later runs report that GPU as failed and every other GPU of the Compute Queue and System memory checks as skipped, and the GPU memory of that GPU's queue and of the stopped check stays reserved.

- RDC no longer loads diagnostic kernels from the working directory of the process that runs them (`rdcd`, or a program that embeds RDC).

- `rdci diag`'s System memory check reports a value mismatch as its GPU's failure; `rdcd` logs it at debug level instead of always printing it to its standard output.

- The `rdc_diag_kernel_tests` program of the RDC test package also checks the diagnostic kernels installed under `lib/rdc/hsaco`; before, it checked only the build machine's source tree and reported its checks as skipped when that tree was absent.

- The compute process check of `rdci diag` now finds the processes on GPU partitions.

- The compute process check of `rdci diag` is now skipped, instead of passed, when it can find none of the group's GPUs.

- The compute process check of `rdci diag` now reports a process that holds GPU memory while it runs no kernel.
  - A process that holds no GPU memory and runs no kernel, or whose use of the GPU AMD SMI cannot read, is no longer reported.

- In a build with CPU support, the checks of `rdci diag` and `rdc_test_case_run()` no longer check a GPU in place of a CPU of the group, and they skip a group of CPUs only.

- `rdc_test_case_run()` returns `RDC_ST_OK` and a Skip or Fail result that says why when a test cannot run: no diagnostic module on the host offers it, its module cannot run it (such as an RVS test without a configuration), the group has no GPU, or the compute process or node topology check cannot read what it needs from AMD SMI.
  - It returned an error status, and through `rdcd` no result.

- **The job calls return `RDC_ST_BAD_PARAMETER` for a job ID that is not valid UTF-8, in both modes**, and through `rdcd` the group calls do the same for such a name.
  - Through `rdcd`, these calls returned `RDC_ST_CLIENT_ERROR`, and embedded RDC accepted such a job ID. A job ID with a control character from U+0080 to U+009F is refused too, as such a name already was.

- `rdci -v`, `rdcd -v` and the rdcd version that `rdci discovery -v` shows are the RDC version of the build. They were 1.3.0 for every RDC version.

- **Job statistics list a job's processes in manual mode, and record the end of a process that ended shortly before the job stopped.**
  - Manual mode listed no processes, and watches of notification events got no samples. Automatic mode could leave a process's stop time at 0 when the process ended up to about 2 seconds before the job stopped.

- **`GPU_UTIL` of a compute partition listed as a GPU is that partition's own utilization.**
  - In a partition mode other than SPX, the first partition reported the whole GPU's utilization and the other partitions reported none. On MI450 GPUs this needs an AMD SMI that reports per-partition busy values; with an older one, these GPUs report no `GPU_UTIL`.

- **`GPU_UTIL` and `GPU_MM_DEC_UTIL` of a partition `gS.P`, as in `rdci dmon -i g0.1` or in a group, are that partition's own utilization.**
  - With recent GPU drivers in a partition mode other than SPX, partition 0 reported the whole GPU's utilization and the other partitions reported none. A partition whose own utilization cannot be read now reports none, as on MI450 GPUs with an AMD SMI that does not report per-partition busy values.

## RDC 1.5.0 for ROCm 10.3.0

### Changed

- **`rdc_policy_register()` returns `RDC_ST_GROUP_NOT_FOUND` for a GPU group that does not exist**, and through `rdcd` it returns `RDC_ST_MAX_LIMIT` when `rdcd` already serves 64 policy registrations from all of its clients. Through `rdcd`, it also waits up to 5 seconds for `rdcd` to admit the registration; with an `rdcd` older than this release, the first registration of a connection takes up to 5 seconds.

- `rdcd` pings the connection of each client every 60 seconds and closes a connection whose client does not answer within 20 seconds.

- `rdcd` runs at most two diagnostics at a time, `rdc_diagnostic_run()` and `rdc_test_case_run()` together for all of its clients, and returns `RDC_ST_MAX_LIMIT` for another, so that clients cannot keep the GPUs busy with diagnostics without limit. A run keeps its place until it ends, also after its client has gone away.

- **`rdc_health_get()` returns `RDC_ST_GROUP_NOT_FOUND` for a GPU group that does not exist**.
  - It returned `RDC_ST_OK` with no health watches, so `rdci health -f` showed every watch as Off and exited successfully, and `rdci health -c` failed asking for watches to be enabled. Both commands now fail with a message that the group does not exist.

- **`rdc_field_watch()` documents that a `max_keep_samples` or `max_keep_age` of 0 keeps no samples**.
  - The documentation said 0 meant no limit. To keep every sample, pass a large value, such as `UINT32_MAX`.

- `rdc_job_start_stats()` returns `RDC_ST_MAX_LIMIT` for a group of more than `RDC_MAX_NUM_GPUS_PER_JOB` (16) GPUs, the most that `rdc_job_info_t` holds.

- `rdc_job_get_stats()` fills `gpus[0]` to `gpus[num_gpus - 1]`, ordered by `gpu_id`, which names the GPU or GPU partition of each entry. It used to place each GPU at the index of its GPU ID. The summary averages each statistic over the GPUs that have samples for it.

- `rdci stats -j` labels each GPU by its ID, such as `GPU 3`, or `GPU g0.1` for partition 1 of GPU 0, instead of by its position in the job. The JSON keys follow, such as `gpu_3` and `gpu_g0.1`. A statistic without samples prints as `N/A` in the text output and as `null` in JSON, instead of zeros and a minimum of 18446744073709551615. PCIe standard deviations print with two decimals, like the other statistics.

- `rdcd` exits with status 1 for an unknown option or a missing option argument, instead of ignoring it and starting, and whenever it finds another `rdcd` running; it exited with status 0 when two started at the same time.

- A non-root `rdcd` no longer refuses to start when it cannot read the lock file of the root `rdcd`, `/var/run/rdcd.lock`. It still stops when it can read that file and the root `rdcd` holds it.

### Resolved Issues

- `rdcd` no longer keeps a thread and memory for each policy registration whose client went away, and no longer hangs at shutdown while policy registrations arrive. Unregistering the policies of a group also ends a registration whose client stays connected but stopped reading notifications.

- All clients registered for the policies of one GPU group receive every notification. Each notification went to only one of them, and a client could miss some when several GPUs met a condition at once.
  - `rdcd` holds up to 1,024 notifications for a client that is slow to read them, and drops the oldest beyond that.

- `rdc_policy_register()` through `rdcd` works again for a group whose registration ended by itself, for example because `rdcd` restarted. It returned `RDC_ST_CONFLICT` for that group until the connection was closed.

- `rdci diag`, and `rdc_diagnostic_run()` and `rdc_test_case_run()` with `rdcd`, report the error of a diagnostic that `rdcd` cannot run, for example for a GPU group that does not exist, and return `RDC_ST_CLIENT_ERROR` when `rdcd` cannot be reached. They reported success with an empty or stale result.

- `rdc_diagnostic_run()` and `rdc_test_case_run()` with `rdcd` no longer crash when `config` is NULL.

- `rdci health -s` on a GPU group that does not exist no longer leaves an unused field group in rdcd. Repeated failures filled the field group table, and commands that need a new field group, such as `rdci dmon`, then failed until rdcd was restarted.

- `rdc_status_string()` now describes `RDC_ST_DISABLED_MODULE`. It returned "Unknown", so the rdcd log reported a disabled module as an unknown error.

- `RDC_FI_POWER_USAGE` now reports the socket power of AMD Instinct MI300 and newer GPUs. It reported 4294967295000000 µW, so power policies on these GPUs triggered on every check.
  - Partitions that have no socket power reading of their own now report N/A instead.

- `rdci topo` without `-i` now always reports that the GPU index is missing. It could instead skip that check and print the topology of an arbitrary GPU or an unrelated error.

- RDC no longer reports another GPU's XGMI link states, or garbage values that could crash `rdcd`, for a GPU whose link status AMD SMI cannot read. That GPU now reports no links.
  - `rdci link` now prints an error and exits with a nonzero status when it cannot get the link status, instead of printing nothing and exiting with 0.

- `rdcd` no longer crashes reading `RDC_FI_GPU_CLOCK` or `RDC_FI_MEM_CLOCK` when AMD SMI reports no current clock level, as it does for a power-gated clock domain on some APUs. The field is N/A then.

- Fields that AMD SMI cannot read are N/A instead of AMD SMI's "not available" value, such as 4294967295 for `RDC_FI_GPU_GFX_BUSY_INST` or 65535 for `RDC_FI_GPU_VCN_BUSY_INST` on Radeon GPUs. This covers the utilization and clock fields, the `RDC_FI_GPU_*_BUSY_INST` fields, and the `RDC_HEALTH_*` throttle and residency counters.

- `RDC_FI_ECC_CORRECT_TOTAL`, `RDC_FI_ECC_UNCORRECT_TOTAL`, and `RDC_FI_ECC_DEFERRED_TOTAL` are N/A on GPUs without ECC, like the per-block ECC fields, instead of 0. The memory health check still checks such a GPU's retired pages.

- `RDC_FI_GPU_MEMORY_CUR_BANDWIDTH` is N/A instead of 0 when the GPU reports no memory activity.

- `rdci group -l` lists 64 groups, the most RDC holds; it reported `The max limit reached`.

- `rdc_job_get_stats()` and `rdc_policy_get()` with `rdcd` no longer report more GPUs, processes, or policies than the `rdcd` reply carries, or read past the entries it carries.

- `rdci topo` and `rdc_device_topology_get()` now report the links of the requested GPU. They reported links between other GPU pairs, which showed the wrong link types on systems where GPU pairs are not all linked the same way, such as XGMI hives joined by PCIe.
  - `rdci topo` now exits with an error code when the GPU index is out of range or the topology query fails, instead of exiting 0, and `rdc_device_topology_get()` reports link types RDC does not define as `RDC_IOLINK_TYPE_UNDEFINED`.

- RDC checks GPU policy conditions every 500 ms, as intended. It checked them every 0.5 ms, which read every GPU in a policy group thousands of times per second and kept `rdcd` busy on a CPU core.

- Deleting a GPU group stops its policies. RDC kept checking the policies of a deleted group on whatever GPUs an uninitialized group record held, and with the GPU reset action could reset those GPUs.

- Setting or deleting policies while RDC checks them, and registering for policy notifications with `rdcd`, are now thread-safe.

- `rdc_policy_set()` returns `RDC_ST_GROUP_NOT_FOUND` for a GPU group that does not exist, instead of accepting the policy, and `rdci policy` exits with the status of a failed set.

- A process that uses AMD SMI itself keeps working AMD SMI handles after it starts RDC in embedded mode. Loading RDC shut AMD SMI down and initialized it again, which invalidated the handles of the host process. Such a process must pass `AMDSMI_INIT_AMD_CPUS` in its first `amdsmi_init()` call for RDC to read CPU fields.

- `rdc_start_embedded()` returns `RDC_ST_FAIL_LOAD_MODULE`, and `rdcd` exits with an error, when AMD SMI fails to initialize. Both aborted the process.

- GPU indexes no longer shift when AMD SMI fails to identify a GPU, unless AMD SMI also lists CPUs and no identified GPU shares that GPU's socket. That GPU keeps its index and is reported as unavailable until AMD SMI identifies it: `rdci discovery` lists it as `unavailable`, `rdci link` shows no links for it, `rdci topo` shows no link to it, and its fields read N/A instead of another GPU's values. `rdci config` sets and clears the settings of a group that holds such a GPU on the other GPUs, instead of stopping at it; after a set, that GPU gets the settings once AMD SMI identifies it.

- The node topology check of `rdci diag` reports the link weight between each pair of GPUs in the group. It reported each GPU's weight to itself.

- Opening or stopping an RDC handle no longer crashes the process when another handle is in use, and concurrent `rdc_connect()` calls no longer fail at random.

- Certificates signed with the RDC certificate authority setup in `authentication/openssl.cnf` can no longer sign other certificates. A certificate request could ask to become a signing certificate, and its holder could then create client and server certificates that `rdcd` and `rdci` trust.
  - If you signed requests that other people created, check the certificates in the `newcerts` directory of your CA for `CA:TRUE`. If you find one, create a new root certificate and reissue all certificates.

- A compute partition's `RDC_FI_GPU_CLOCK` no longer reports 65535 MHz or another partition's clock when the GPU lists unavailable clock readings before the available ones. It stops updating, instead of reporting a wrong clock, when the GPU's partition count drops to the partition's index or below while the partition is watched (for example, when AMD SMI reports the partition profile as not supported).
  - A reading of 0 MHz now counts like any other. RDC skipped it, so partitions could report another partition's clock, or no clock.

- `rdci discovery` now reports an error instead of exiting successfully with an incomplete GPU list when `rdcd` cannot read a GPU's attributes. Failed `rdc_device_get_attributes()` calls now return zeroed attributes, and `rdcd` replies to failed requests no longer contain garbage values.

- `rdc_job_get_stats()` and `rdci stats -j` report every GPU of a job. Only the GPU with the lowest ID was summarized, and the entries of the other GPUs were not filled in. Job statistics for a GPU partition, or for a GPU whose ID is above 15, no longer crash `rdcd`. A GPU without a total memory reading reports memory utilization as unavailable instead of failing the call, and memory utilization is no longer inflated on GPUs with 400 GiB of memory or more.

- `rdcd` no longer crashes during `rdci diag`, and later diagnostic runs and profiler fields keep working. Repeated `rdci diag` runs also no longer use up GPU memory in `rdcd`.
  - After the first `rdci diag`, `rdcd` keeps the ROCm runtime loaded until it stops, as it already does after the first profiler field read, so changing the GPU partition mode needs `rdcd` stopped. `rdci diag` requests that check the same GPU take turns on its compute queue; requests for different GPUs run at the same time.

- `rdci diag` now runs the Compute Queue and System memory checks on AMD Instinct MI455X GPUs instead of skipping them.

- `field_id_string()` returns `INVALID` for a field ID that RDC does not know, for example one that a newer `rdcd` reports. It read past the end of RDC's field table, which could crash the program.

- Log lines that several threads write at the same time no longer run into each other.

- `rdc_group_gpu_create()` with `RDC_GROUP_DEFAULT` fails, and creates no group, when it cannot add one of the GPUs. It returned success with that GPU missing, or failed and left the group behind.

- A path that `get_rocm_path()` returned no longer changes when the function is called again, and the function is safe to call from several threads.

- `rdc_device_get_component_version()` no longer crashes `rdcd` when AMD SMI gives no build string. It then reports AMD SMI's version as major.minor.release.

- RDC no longer writes past its list of supported fields when its telemetry libraries support more than 8192 fields together. The list then holds the first 8192, and a watch keeps all the fields that it asks for.

- `RDC_FI_GPU_PARTITION_COUNT` now reports how many compute partitions the GPU is split into, for example 1 in SPX mode. It reported 65535 or N/A in every partition mode on most GPUs.
  - A GPU that cannot be partitioned now reports 1.

- Stopping `rdcd`, or embedded RDC with `rdc_stop_embedded()`, no longer hangs. Rarely, the stop never returned and the process had to be killed.

- Field watches with a `max_keep_samples` above 2147483647, such as `UINT32_MAX`, no longer crash `rdcd` or the process that embeds RDC.

- `rdcd` exits with an error when it cannot listen on its port, for example when another process uses the port, and the message asks whether `rdcd` is already running. It printed "Server listening" and then crashed.

- `rdc_stop_embedded()` after `rdc_config_set()` no longer aborts with "terminate called without an active exception".

- `rdcd` names the owner of a lock file that it cannot open, instead of reporting "Numerical result out of range". It no longer reports "Bad file descriptor" for a lock file that does not exist, and prints the path of a lock file that it cannot read.

- `rdcd` no longer follows a symbolic link at its lock file path or writes into a file that belongs to another user or has another name, and a root `rdcd` no longer refuses to start because of a `/tmp/rdcd.lock` that another user created and locked. For a lock file it refuses to use, `rdcd` exits with an error that names it.

- When `rdcd` takes more than 5 seconds to stop, another SIGTERM or SIGINT ends it at once, with status 1.

- `rdcd` no longer crashes when the watches due in one update read more than 8,192 GPU-field pairs from AMD SMI, for example two `rdci dmon` sessions of 128 fields on 64 GPUs each.

- `rdcd` no longer crashes listing more than 128 (`RDC_MAX_NUM_DEVICES`) GPUs and GPU partitions; `rdc_device_get_all()` lists the first 128.

- `rdci policy --reg` no longer uses a whole CPU core once rdcd goes away, and no longer reads freed memory as it exits. With a connection to rdcd, `rdc_policy_unregister()` and `rdc_disconnect()` now wait for a running policy callback to return, and `rdc_policy_register()` works again for a group that was unregistered; it used to return `RDC_ST_CONFLICT` for that group until the connection was closed.

## RDC 1.4.0 for ROCm 10.2.0

### Resolved Issues

- The `RDC_FI_GPU_MEMORY_CUR_BANDWIDTH` fix for zero readings under DMA or copy-only memory traffic is now included.

- `rdci dmon` and `rdci health -s` name the missing group again, for example `Cannot find the group 4242`. Since ROCm 7.12 they printed only `Group not found` (or `Fieldgroup not found` for a missing field group in `rdci dmon`).

## RDC 1.3.1 for ROCm 10.1.0

### Removed

- Removed the unused `GetBlockNameStr()` test helper and its GPU block name map. Nothing called it, and its `static_assert` on `AMDSMI_GPU_BLOCK_LAST` broke the RDC build whenever AMD SMI added an IP block (#10949).

### Resolved Issues

- `RDC_FI_ECC_CORRECT_TOTAL`, `RDC_FI_ECC_UNCORRECT_TOTAL`, and `RDC_FI_ECC_DEFERRED_TOTAL` no longer hang when AMD SMI defines GPU blocks above bit 31. The block iteration used a 32-bit counter that wrapped to zero instead of terminating.

## RDC 1.3.1 for ROCm 7.14.0

### Added

- **Added 59 new telemetry fields to close the gap with Device Metrics Exporter (DME)**.
  - Energy: `RDC_FI_GPU_ENERGY` — total energy consumed via `amdsmi_get_energy_count()`.
  - Temperature: `RDC_FI_GPU_JUNCTION_TEMP` — dedicated junction/hotspot temperature field.
  - Clock ranges: `RDC_FI_GPU_CLOCK_MIN`, `RDC_FI_GPU_CLOCK_MAX` — min/max GPU clock frequencies. Additional clock types: `RDC_FI_SOC_CLOCK`, `RDC_FI_VCLK0`, `RDC_FI_DCLK0`.
  - Memory: `RDC_FI_GPU_MEMORY_FREE` (free VRAM), visible VRAM (`RDC_FI_GPU_VIS_VRAM_TOTAL/USED/FREE`), GTT memory (`RDC_FI_GPU_GTT_TOTAL/USED/FREE`).
  - PCIe: `RDC_FI_PCIE_SPEED`, `RDC_FI_PCIE_MAX_SPEED`, `RDC_FI_PCIE_REPLAY_ROLLOVER`, `RDC_FI_PCIE_BANDWIDTH_BIDIR` with sentinel value handling for APU platforms.
  - Instantaneous activity: `RDC_FI_GPU_GFX_BUSY_INST`, `RDC_FI_GPU_VCN_BUSY_INST`, `RDC_FI_GPU_JPEG_BUSY_INST` from `gpu_metrics.xcp_stats`.
  - ECC deferred errors: 19 per-block deferred error fields (`RDC_FI_ECC_*_DE`) plus `RDC_FI_ECC_DEFERRED_TOTAL`, reading `deferred_count` from `amdsmi_error_count_t`.
  - Violation/throttle metrics: 19 new `RDC_HEALTH_*` fields covering accumulated counts and percentages for processor hot, PPT power, socket/VR/HBM thermal, gfx clock host limits, and low utilization violations via `amdsmi_get_violation_status()`. Driver 1.8 XCP/XCC fields return NOT_SUPPORTED on older platforms.

- **Added automated DME-RDC metric sync check**.
  - New script `tools/dme_rdc_metric_sync_check.py` parses DME's protobuf metric definitions and compares against RDC field enums via a curated mapping file (`tools/dme_rdc_metric_mapping.json`).
  - New GitHub Action (`.github/workflows/rdc-dme-sync-check.yml`) runs weekly and on PRs touching metric definitions. Automatically creates GitHub issues when DME adds metrics not yet tracked in RDC.

### Changed

- Bumped gRPC from 1.67.1 to 1.78.1. See [ROCm/TheRock#4172](https://github.com/ROCm/TheRock/pull/4172).

### Removed

- Removed RVS integration. [RVS](https://github.com/ROCm/ROCmValidationSuite) is built independently of RDC and TheRock, so its integration has been disabled.
  - `BUILD_RVS` now defaults to `OFF` (#7116).

### Resolved Issues

- The `Failed to insert module: N3amd3rdc10RdcRVSLibE` error no longer occurs.

## RDC 1.3.0 for ROCm 7.13.0

### Added

- **Added GFX and memory accumulated activity metrics**.
  - New fields `RDC_FI_GFX_ACTIVITY_ACC` (509), `RDC_FI_MEM_ACTIVITY_ACC` (510), and `RDC_FI_ACCUMULATION_COUNTER` (511) expose the accumulated GFX/memory activity counters and the accumulation cycle counter from amdsmi gpu_metrics. Use `accumulation_counter` as the normalization denominator to compute utilization: `(activity_acc_n - activity_acc_n-1) / (accumulation_counter_n - accumulation_counter_n-1) * 100`.

### Changed

- **Since ROCm 7.12 (RDC 1.3.0), the group APIs report a missing group with a dedicated status**.
  - For a group that does not exist, the GPU group get-info, add, and destroy calls return `RDC_ST_GROUP_NOT_FOUND`, and the field group get-info and destroy calls return `RDC_ST_FLDGROUP_NOT_FOUND`, instead of `RDC_ST_NOT_FOUND`. `rdc_field_watch()` passes both statuses through, and `rdc_health_set()` returns `RDC_ST_GROUP_NOT_FOUND` for a missing GPU group.

### Resolved Issues

- **Fixed broken partition metrics**.  
  - Regardless if GPU was partitioned, RDC only saw the GPU index and no instances due to upstream gpu_metrics changes

## RDC 1.2.0 for ROCm 7.1.0

### Added

- CPU monitoring support with 30+ CPU field definitions through AMD SMI integration.
- CPU partition format support (c0.0, c1.0) for monitoring AMD EPYC processors.
- Mixed GPU/CPU monitoring in single `rdci dmon` command.

### Optimized

- Improved profiler metrics path detection for counter definitions.

### Resolved issues

- Group management issues with listing created/non-created groups.
- ECC_UNCORRECT field behavior.

## RDC for ROCm 7.0.0

### Added

- More profiling and monitoring metrics, especially for AMD Instinct MI300 and newer GPUs.
- Advanced logging and debugging options, including new log levels and troubleshooting guidance.

### Changed

- Completed migration from legacy [ROCProfiler](https://rocm.docs.amd.com/projects/rocprofiler/en/latest/) to [ROCprofiler-SDK](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/).
- Reorganized the configuration files internally and improved [README/installation](https://github.com/ROCm/rocm-systems/blob/develop/projects/rdc/README.md) instructions.
- Updated metrics and monitoring support for the latest AMD data center GPUs.

### Optimized

- Integration with [ROCprofiler-SDK](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/) for performance metrics collection.
- Standalone and embedded operating modes, including streamlined authentication and configuration options.
- Support and documentation for diagnostic commands and GPU group management.
- [RVS](https://rocm.docs.amd.com/projects/ROCmValidationSuite/en/latest/) test integration and reporting.
## RDC for ROCm 6.4.0

### Added

- RDC policy feature
- Power and thermal throttling metrics
- RVS [IET](https://github.com/ROCm/ROCmValidationSuite/tree/a6177fc5e3f2679f98bbbc80dc536d535a43fb69/iet.so), [PEBB](https://github.com/ROCm/ROCmValidationSuite/tree/a6177fc5e3f2679f98bbbc80dc536d535a43fb69/pebb.so), and [memory bandwidth tests](https://github.com/ROCm/ROCmValidationSuite/tree/a6177fc5e3f2679f98bbbc80dc536d535a43fb69/babel.so)
- Link status
- RDC_FI_PROF_SM_ACTIVE metric

### Changed

- Migrated from [rocprofiler v1](https://github.com/ROCm/rocprofiler) to [rocprofiler-sdk](https://github.com/ROCm/rocprofiler-sdk)
- Improved README.md for better usability
- Moved `rdc_options` into `share/rdc/conf/`
- Fixed ABSL in clang18+

## RDC for ROCm 6.3.0

### Added

- [RVS](https://github.com/ROCm/ROCmValidationSuite) integration
- Real time logging for diagnostic command
- `--version` command
- `XGMI_TOTAL_READ_KB` and `XGMI_TOTAL_WRITE_KB` monitoring metrics

## RDC for ROCm 6.2.0

- Added [rocprofiler](https://github.com/ROCm/rocprofiler) dmon metrics
- Added new ECC metrics
- Added [ROCmValidationSuite](https://github.com/ROCm/ROCmValidationSuite) diagnostic command
- Fully migrated to [AMDSMI](https://github.com/ROCm/amdsmi)
  - Removed RASLIB dependency and blobs
  - Removed [rocm_smi_lib](https://github.com/ROCm/rocm_smi_lib) dependency

## RDC for ROCm 6.1.0

- Added `--address` flag to rdcd
- Upgraded from C++11 to C++17
- Upgraded gRPC

## RDC for ROCm 5.5.0

- Added new profiling metrics for RDC dmon module.
