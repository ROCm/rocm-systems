# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

from pathlib import Path
from typing import Dict, List, Tuple

import common
import pandas as pd
import pytest
from common import (
    make_agent,
    make_dispatch,
    make_kernel_symbol,
    make_multiprocess_dispatch_tool_data,
    make_record,
    make_tool_data,
)

from pc_sampling import pc_samples as pc_samples_module
from pc_sampling.code_object_analysis import (
    CodeObjectDisassembly,
    CodeObjectInstruction,
    CodeObjectSymbol,
)
from pc_sampling.pc_samples import (
    ARBITER_BIT_COLUMNS,
    DISPATCH_TRACE_COLUMNS,
    NATIVE_TOOL_SAMPLE_COLUMNS,
    NATIVE_TOOL_SAMPLE_DTYPES,
    build_agent_to_gpu_map_from_json,
    load_pc_sample_records,
    load_pc_samples,
    map_raw_types_to_pipelines,
    pc_samples_from_native_tool,
    pc_samples_from_sdk_json,
    process_pc_sampling_kernel_traces,
)
from utils.utils_analysis import NativeArtifacts

WAITCNT = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT"
TYPE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"
VALU = f"{TYPE_PREFIX}VALU"
LOAD_BASE = 0x7F0000000000
# Kernel 7 runs as dispatches 2 and 1 on node 4. The native tool writes them in
# the order they complete.
NATIVE_TOOL_DISPATCHES = pd.DataFrame({
    "dispatch_id": [2, 1],
    "kernel_id": [7, 7],
    "gpu_id": [4, 4],
    "start_timestamp": [300, 100],
    "end_timestamp": [400, 200],
})
NATIVE_TOOL_KERNELS = pd.DataFrame({
    "kernel_id": [7],
    "kernel_name": ["vecCopy(double*)"],
    "kernel_short_name": ["vecCopy"],
    "code_object_id": [2],
    "mangled_name": ["_Z7vecCopyPd"],
})


def native_tool_samples(rows: List[tuple]) -> pd.DataFrame:
    """Build PC samples with the columns and types of the native tool CSV.

    A row holds the columns up to wave_count. The arbiter bits are left empty.
    """
    empty_bits = (None,) * len(ARBITER_BIT_COLUMNS)
    return pd.DataFrame(
        [row + empty_bits for row in rows], columns=NATIVE_TOOL_SAMPLE_COLUMNS
    ).astype(NATIVE_TOOL_SAMPLE_DTYPES)


def native_tool_files(
    pid: int, node_ids: List[int], dispatch_node_id: int, with_samples: bool
) -> Tuple[NativeArtifacts, Dict[Path, pd.DataFrame]]:
    """Name the files of one process in the PC sampling pass, with their tables."""
    artifact = NativeArtifacts(
        fbase="pc_sampling",
        pid=pid,
        counters=None,
        dispatch=Path(f"dispatch_{pid}"),
        kernel_symbols=Path(f"kernel_symbols_{pid}"),
        agents=Path(f"agents_{pid}"),
        markers=None,
        pc_samples=Path(f"pc_samples_{pid}") if with_samples else None,
    )
    tables = {
        artifact.dispatch: NATIVE_TOOL_DISPATCHES.assign(gpu_id=dispatch_node_id),
        artifact.kernel_symbols: NATIVE_TOOL_KERNELS,
        artifact.agents: pd.DataFrame({"node_id": node_ids}),
    }
    if artifact.pc_samples is not None:
        tables[artifact.pc_samples] = native_tool_samples([
            (1, 2, 6704, 255, 0, VALU, WAITCNT, 12)
        ])
    return artifact, tables


def patch_workload_files(
    monkeypatch: pytest.MonkeyPatch,
    artifacts: List[NativeArtifacts],
    tables: Dict[Path, pd.DataFrame],
    sdk_tool_data_records: List[dict],
) -> None:
    """Make load_pc_samples read the given tables instead of files on disk."""
    monkeypatch.setattr(
        pc_samples_module, "load_code_object_disassemblies", lambda path: {}
    )
    monkeypatch.setattr(
        pc_samples_module, "find_native_artifacts", lambda path: artifacts
    )
    monkeypatch.setattr(
        pc_samples_module,
        "load_pc_sampling_results",
        lambda path: sdk_tool_data_records,
    )
    monkeypatch.setattr(
        pc_samples_module, "read_profiling_csv", lambda path, dtype=None: tables[path]
    )


def test_load_pc_sample_records_empty() -> None:
    """No samples yield an empty df that still carries the normalized columns."""
    df = load_pc_sample_records(make_tool_data())
    assert df.empty
    assert "kernel_id" in df.columns
    assert "stall_reason" in df.columns


@pytest.mark.parametrize("placement", ["stochastic", "host_trap", "mixed"])
def test_load_pc_sample_records_flattens_both_arrays(placement: str) -> None:
    """Both sample arrays are flattened; kernel_id resolved via dispatch."""
    s0 = make_record(5, 0x10, 0, dispatch_id=0)
    s1 = make_record(5, 0x20, 1, dispatch_id=1)
    if placement == "stochastic":
        kwargs = {"stochastic": [s0, s1]}
    elif placement == "host_trap":
        kwargs = {"host_trap": [s0, s1]}
    else:
        kwargs = {"stochastic": [s0], "host_trap": [s1]}
    tool_data = make_tool_data(
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        **kwargs,
    )
    df = load_pc_sample_records(tool_data)
    assert len(df) == 2
    by_offset = dict(zip(df["code_object_offset"], df["kernel_id"]))
    assert by_offset[0x10] == 100
    assert by_offset[0x20] == 101


def test_load_pc_sample_records_missing_snapshot() -> None:
    """A record without a snapshot key yields a None stall_reason, not an error."""
    record = {
        "inst_index": 0,
        "record": {
            "pc": {"code_object_id": 1, "code_object_offset": 0x10},
            "dispatch_id": 0,
            "wave_issued": False,
        },
    }
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert len(df) == 1
    assert df.iloc[0]["stall_reason"] is None


def test_load_pc_sample_records_skips_incomplete_pc() -> None:
    """Records missing code_object_id / offset / inst_index are skipped."""
    valid = make_record(1, 0x10, 0, dispatch_id=0)
    invalid = {
        "inst_index": 0,
        "record": {
            "pc": {"code_object_id": None, "code_object_offset": 0x10},
            "dispatch_id": 1,
            "wave_issued": True,
            "snapshot": {},
        },
    }
    df = load_pc_sample_records(make_tool_data(stochastic=[valid, invalid]))
    assert len(df) == 1


def test_load_pc_sample_records_unmapped_dispatch_kernel_id_none() -> None:
    """A dispatch_id absent from kernel_dispatch leaves kernel_id None."""
    df = load_pc_sample_records(
        make_tool_data(stochastic=[make_record(1, 0x10, 0, dispatch_id=99)])
    )
    assert df.iloc[0]["kernel_id"] is None


def test_load_pc_sample_records_missing_wave_measurements_are_none() -> None:
    """A record may omit either wave measurement without failing to normalize."""
    sample = make_record(1, 0x10, 0, dispatch_id=0)

    records = load_pc_sample_records(make_tool_data(stochastic=[sample]))

    assert pd.isna(records.iloc[0]["exec_mask"])
    assert pd.isna(records.iloc[0]["wave_cnt"])


def test_load_pc_sample_records_keeps_full_width_exec_mask() -> None:
    """A full wave64 mask survives normalization bit for bit."""
    all_ones_wave64 = 2**64 - 1
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(1, 0x10, 0, dispatch_id=0, exec_mask=all_ones_wave64),
                make_record(1, 0x10, 1, dispatch_id=0),
            ]
        )
    )

    assert records.iloc[0]["exec_mask"] == all_ones_wave64


def test_build_agent_to_gpu_map_single_gpu() -> None:
    """Map one GPU agent to GPU index 0, ignoring CPU agents."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=20, node_id=2, agent_type=2),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {20: 0}


def test_build_agent_to_gpu_map_two_gpus() -> None:
    """Assign sequential GPU indices to multiple GPU agents sorted by node_id."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=30, node_id=3, agent_type=2),
        make_agent(handle=20, node_id=2, agent_type=2),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {20: 0, 30: 1}


def test_build_agent_to_gpu_map_no_gpu_agents() -> None:
    """Return an empty map when no GPU agents are present."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=11, node_id=2, agent_type=1),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {}


def test_build_agent_to_gpu_map_empty() -> None:
    """Return an empty map when the agents list is empty."""
    assert build_agent_to_gpu_map_from_json([]) == {}


def test_dispatch_trace_without_processes_warns_and_returns_empty(monkeypatch) -> None:
    """Return an empty DataFrame with the trace columns, and warn."""
    mock_warning = common.patch_console(
        monkeypatch, "pc_sampling.pc_samples", "warning"
    )["warning"]

    df = process_pc_sampling_kernel_traces([])

    assert df.empty
    assert list(df.columns) == DISPATCH_TRACE_COLUMNS
    mock_warning.assert_called_once_with(
        "PC sampling results not found. Cannot build dispatch data."
    )


def test_dispatch_trace_with_agent_info() -> None:
    """Verify column selection, GPU mapping, kernel names, and timestamps."""
    tool_data = make_tool_data(
        kernel_symbols=[
            make_kernel_symbol(12, 2, "vecCopy"),
            make_kernel_symbol(13, 2, "vecAdd"),
            make_kernel_symbol(14, 2, "vecMul"),
        ],
        kernel_dispatch=[
            make_dispatch(
                1, 12, agent_handle=20, start=1981199661678356, end=1981199662835032
            ),
            make_dispatch(2, 13, agent_handle=30, start=2000, end=3000),
            make_dispatch(3, 14, agent_handle=99, start=4000, end=5000),
        ],
        agents=[
            make_agent(handle=10, node_id=1, agent_type=1),
            make_agent(handle=20, node_id=2, agent_type=2),
            make_agent(handle=30, node_id=3, agent_type=2),
        ],
        pid=42,
    )

    df = process_pc_sampling_kernel_traces([pc_samples_from_sdk_json(tool_data, [])])

    # Correct shape and columns
    assert len(df) == 3
    assert list(df.columns) == DISPATCH_TRACE_COLUMNS

    # Multi-GPU mapping: handle 20 -> GPU 0, handle 30 -> GPU 1, unknown -> 0
    assert df["GPU_ID"].tolist() == [0, 1, 0]
    assert df["PID"].tolist() == [42, 42, 42]
    assert df["Kernel_Name"].tolist() == ["vecCopy", "vecAdd", "vecMul"]

    # Timestamps passed through unchanged
    assert df["Start_Timestamp"].iloc[0] == 1981199661678356
    assert df["End_Timestamp"].iloc[0] == 1981199662835032


def test_dispatch_trace_no_gpu_agents() -> None:
    """Default GPU_ID to 0 when no GPU agents are present."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 12, agent_handle=99, start=1000, end=2000)],
        agents=[make_agent(handle=10, node_id=1, agent_type=1)],
    )
    df = process_pc_sampling_kernel_traces([pc_samples_from_sdk_json(tool_data, [])])
    assert len(df) == 1
    assert df["GPU_ID"].iloc[0] == 0


def test_dispatch_trace_unmapped_kernel_id() -> None:
    """A dispatch whose kernel_id is absent from kernel_symbols maps to None."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 999, agent_handle=20, start=1, end=2)],
        agents=[make_agent(handle=20, node_id=2, agent_type=2)],
    )
    df = process_pc_sampling_kernel_traces([pc_samples_from_sdk_json(tool_data, [])])
    assert len(df) == 1
    assert df.iloc[0]["Kernel_Name"] is None


def test_dispatch_trace_renumbers_colliding_dispatch_ids() -> None:
    """Give every process's dispatch an id unique across the workload."""
    combined_trace = process_pc_sampling_kernel_traces([
        pc_samples_from_sdk_json(tool_data, [])
        for tool_data in make_multiprocess_dispatch_tool_data()
    ])

    # Both records carry a process-local dispatch 0.
    assert combined_trace["Dispatch_Id"].tolist() == [1, 2, 3]
    assert combined_trace["PID"].tolist() == [101, 101, 202]


def test_dispatch_trace_preserves_single_process_ids() -> None:
    """Leave a lone process's dispatch ordering untouched."""
    single_record = make_multiprocess_dispatch_tool_data()[0]

    combined_trace = process_pc_sampling_kernel_traces([
        pc_samples_from_sdk_json(single_record, [])
    ])

    assert combined_trace["Dispatch_Id"].tolist() == [1, 2]


def test_workload_prefers_the_files_of_the_native_tool(monkeypatch) -> None:
    """The files of the native tool are read when they hold samples."""
    artifact, tables = native_tool_files(
        100, node_ids=[4], dispatch_node_id=4, with_samples=True
    )
    patch_workload_files(monkeypatch, [artifact], tables, [make_tool_data(pid=200)])

    pids = [
        process_samples.pid for process_samples in load_pc_samples("workload", None)
    ]

    assert pids == [100]


@pytest.mark.parametrize(
    "with_native_tool_files", [True, False], ids=["no_samples", "no_files"]
)
def test_workload_without_samples_from_the_native_tool_reads_the_sdk_json(
    monkeypatch, with_native_tool_files
) -> None:
    """The rocprofiler-sdk tool JSON is read when the native tool wrote no samples."""
    artifacts, tables = [], {}
    if with_native_tool_files:
        artifact, tables = native_tool_files(
            100, node_ids=[4], dispatch_node_id=4, with_samples=False
        )
        artifacts = [artifact]
    patch_workload_files(monkeypatch, artifacts, tables, [make_tool_data(pid=200)])

    pids = [
        process_samples.pid for process_samples in load_pc_samples("workload", None)
    ]

    assert pids == [200]


def test_native_tool_gpu_ids_number_the_nodes_of_every_process(monkeypatch) -> None:
    """GPU ids number the nodes of every process, so one GPU keeps one id."""
    first, first_tables = native_tool_files(
        100, node_ids=[4, 5], dispatch_node_id=5, with_samples=True
    )
    second, second_tables = native_tool_files(
        200, node_ids=[4], dispatch_node_id=4, with_samples=False
    )
    patch_workload_files(
        monkeypatch, [first, second], {**first_tables, **second_tables}, []
    )

    gpu_ids = [
        process_samples.dispatches["gpu_id"].unique().tolist()
        for process_samples in load_pc_samples("workload", None)
    ]

    assert gpu_ids == [[1], [0]]


def test_native_tool_samples_take_the_kernel_of_their_dispatch() -> None:
    """A sample gets the kernel of its dispatch, and none for an unknown dispatch."""
    samples = native_tool_samples([
        (1, 2, 6704, 255, 0, VALU, WAITCNT, 12),
        (9, 2, 6708, 255, 0, VALU, WAITCNT, 12),
    ])

    process_samples = pc_samples_from_native_tool(
        100, samples, NATIVE_TOOL_DISPATCHES, NATIVE_TOOL_KERNELS, {4: 0}, [], None
    )

    assert process_samples.samples["kernel_id"].iloc[0] == 7
    assert pd.isna(process_samples.samples["kernel_id"].iloc[1])


def test_native_tool_stall_reason_is_dropped_for_an_issued_wave() -> None:
    """A stall reason is kept only for a wave that did not issue."""
    samples = native_tool_samples([
        (1, 2, 6704, 255, 1, VALU, WAITCNT, 12),
        (1, 2, 6708, 255, 0, VALU, WAITCNT, 12),
    ])

    process_samples = pc_samples_from_native_tool(
        100, samples, NATIVE_TOOL_DISPATCHES, NATIVE_TOOL_KERNELS, {4: 0}, [], None
    )

    assert pd.isna(process_samples.samples["stall_reason"].iloc[0])
    assert process_samples.samples["stall_reason"].iloc[1] == WAITCNT


def test_native_tool_host_trap_sample_keeps_its_full_mask() -> None:
    """A host trap sample keeps all 64 bits of its mask and has no wave fields."""
    samples = native_tool_samples([
        (1, 2, 6704, 0xFFFFFFFFFFFFFFFF, None, None, None, None)
    ])

    process_samples = pc_samples_from_native_tool(
        100, samples, NATIVE_TOOL_DISPATCHES, NATIVE_TOOL_KERNELS, {4: 0}, [], None
    )

    sample = process_samples.samples.iloc[0]
    assert sample["exec_mask"] == 0xFFFFFFFFFFFFFFFF
    assert pd.isna(sample["wave_issued"])
    assert pd.isna(sample["wave_cnt"])


def test_native_tool_dispatches_are_put_in_launch_order() -> None:
    """Dispatches are sorted by id, and each gets the GPU id of its node."""
    process_samples = pc_samples_from_native_tool(
        100,
        native_tool_samples([]),
        NATIVE_TOOL_DISPATCHES,
        NATIVE_TOOL_KERNELS,
        {4: 3},
        [],
        None,
    )

    assert process_samples.dispatches["dispatch_id"].tolist() == [1, 2]
    assert process_samples.dispatches["gpu_id"].tolist() == [3, 3]


def test_native_tool_instructions_are_keyed_by_offset_from_the_load_base() -> None:
    """Instruction text and source line are found by offset from the load base."""
    disassembly = CodeObjectDisassembly(
        code_object_id=2,
        load_base=LOAD_BASE,
        symbols=[
            CodeObjectSymbol(
                name="_Z7vecCopyPd",
                virtual_address=LOAD_BASE + 0x1A30,
                instructions=[
                    CodeObjectInstruction(
                        virtual_address=LOAD_BASE + 0x1A30,
                        instruction="s_waitcnt vmcnt(0)",
                        source="vcopy.cpp:42",
                    )
                ],
            )
        ],
    )

    process_samples = pc_samples_from_native_tool(
        100,
        native_tool_samples([]),
        NATIVE_TOOL_DISPATCHES,
        NATIVE_TOOL_KERNELS,
        {4: 0},
        [disassembly],
        None,
    )

    assert process_samples.load_bases == {2: LOAD_BASE}
    assert process_samples.instructions == {
        (2, 0x1A30): ("s_waitcnt vmcnt(0)", "vcopy.cpp:42")
    }


@pytest.mark.parametrize("gpu_arch", ["gfx942", "gfx950"])
def test_raw_types_map_to_the_pipeline_that_runs_them(gpu_arch) -> None:
    """A raw type maps to its pipeline. NO_INST and a missing type get none."""
    inst_types = pd.Series(
        [
            f"{TYPE_PREFIX}TEX",
            f"{TYPE_PREFIX}BRANCH_NOT_TAKEN",
            f"{TYPE_PREFIX}MATRIX",
            f"{TYPE_PREFIX}NO_INST",
            None,
        ],
        dtype="string",
    )

    pipelines = map_raw_types_to_pipelines(inst_types, gpu_arch)

    assert pipelines.fillna("").tolist() == ["VMEM_TEX", "MISC", "MATRIX", "", ""]


def test_unknown_raw_type_stops_the_analysis() -> None:
    """A raw type that the sample classifier does not know raises ValueError."""
    inst_types = pd.Series([VALU, f"{TYPE_PREFIX}DUAL_VALU"], dtype="string")

    with pytest.raises(ValueError, match="DUAL_VALU"):
        map_raw_types_to_pipelines(inst_types, "gfx942")


def test_raw_types_get_no_pipeline_on_a_gpu_without_a_sample_classifier() -> None:
    """Only a GPU with a sample classifier maps raw types."""
    inst_types = pd.Series([VALU, f"{TYPE_PREFIX}DUAL_VALU"], dtype="string")

    assert map_raw_types_to_pipelines(inst_types, "gfx90a").isna().all()


def test_native_tool_stochastic_sample_keeps_its_arbiter_bits() -> None:
    """A stochastic sample keeps its issue and stall bits and gets its pipeline."""
    samples = native_tool_samples([(1, 2, 6704, 255, 0, VALU, WAITCNT, 12)])
    samples.loc[:, ARBITER_BIT_COLUMNS] = False
    samples.loc[:, "arb_state_issue_lds"] = True

    process_samples = pc_samples_from_native_tool(
        100, samples, NATIVE_TOOL_DISPATCHES, NATIVE_TOOL_KERNELS, {4: 0}, [], "gfx942"
    )

    sample = process_samples.samples.iloc[0]
    assert sample["pipeline"] == "VALU"
    assert [column for column in ARBITER_BIT_COLUMNS if sample[column]] == [
        "arb_state_issue_lds"
    ]
