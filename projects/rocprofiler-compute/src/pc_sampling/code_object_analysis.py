# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Code-object disassembly analysis utilities.

Parse the per-process code-object info artifact emitted by the native PC
sampling collector into a per-code-object instruction tree. The artifact holds
ISA for dispatched kernels only.

Also maps a disassembled instruction to the execution pipeline that runs it.
"""

import json
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Optional

import yaml

import config
from pc_sampling.instruction_types import LlvmInstructionType
from utils.logger import console_warning
from utils.utils_common import canonical_config_arch

CODE_OBJ_INFO_GLOB = "**/*_code_obj_info.json"


class CodeObjectInstruction(NamedTuple):
    """One disassembled instruction within a code object."""

    virtual_address: int
    instruction: Optional[str]
    source: Optional[str]


class CodeObjectSymbol(NamedTuple):
    """One kernel symbol within a code object, and the instructions it spans."""

    name: Optional[str]
    virtual_address: int
    instructions: list[CodeObjectInstruction]


class CodeObjectDisassembly(NamedTuple):
    """A code object and every symbol disassembled from it.

    load_base is the load address of the code object. It is None when the code
    object info has no load_base.
    """

    code_object_id: int
    load_base: Optional[int]
    symbols: list[CodeObjectSymbol]


def parse_code_object_info(data: dict[str, Any]) -> list[CodeObjectDisassembly]:
    """Parse a code-object info dict into a per-object symbol tree.

    Keeps only virtual addresses: the artifact's own ``code_object_offset`` is
    a file offset, which callers cannot rebase onto the runtime load_base.
    """
    return [
        CodeObjectDisassembly(
            code_object_id=code_object["id"],
            load_base=code_object.get("load_base"),
            symbols=[_to_symbol(symbol) for symbol in code_object.get("symbols", [])],
        )
        for code_object in data.get("code_objects", [])
    ]


def load_code_object_disassemblies(
    workload_path: str,
) -> dict[int, list[CodeObjectDisassembly]]:
    """Discover and parse every code-object info file under a workload.

    Returns a pid to disassemblies map. A file whose name does not start with
    an integer pid, or that fails to parse, is skipped with a warning.
    """
    disassemblies_per_pid: dict[int, list[CodeObjectDisassembly]] = {}
    for json_path in sorted(Path(workload_path).glob(CODE_OBJ_INFO_GLOB)):
        pid = _parse_pid(json_path)
        if pid is None:
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            console_warning(f"Code object info: failed to parse {json_path}: {error}")
            continue
        disassemblies_per_pid[pid] = parse_code_object_info(data)
    return disassemblies_per_pid


def _parse_pid(json_path: Path) -> Optional[int]:
    """Extract the leading integer pid from a code-object info filename."""
    pid_text = json_path.name.split("_", 1)[0]
    if not pid_text.isdigit():
        console_warning(f"Code object info: no pid prefix in {json_path.name}")
        return None
    return int(pid_text)


def _to_symbol(symbol: dict[str, Any]) -> CodeObjectSymbol:
    """Convert one raw symbol dict into a CodeObjectSymbol."""
    return CodeObjectSymbol(
        name=symbol.get("name"),
        virtual_address=symbol["virtual_address"],
        instructions=[
            _to_instruction(instruction)
            for instruction in symbol.get("instructions", [])
        ],
    )


def _to_instruction(instruction: dict[str, Any]) -> CodeObjectInstruction:
    """Convert one raw instruction dict into a CodeObjectInstruction."""
    return CodeObjectInstruction(
        virtual_address=instruction["virtual_address"],
        instruction=instruction.get("name"),
        source=instruction.get("comment"),
    )


class InstructionPipelines:
    """The generated table of the instruction type that the compiler assigns to
    each mnemonic prefix, read once per architecture."""

    # Analyze can process workloads from various GPU architectures, so each one
    # keeps its own prefixes, the prefix lengths worth trying, and the answers
    # already worked out.
    pipeline_by_prefix: ClassVar[
        dict[Optional[str], dict[str, LlvmInstructionType]]
    ] = {}
    prefix_lengths: ClassVar[dict[Optional[str], list[int]]] = {}
    pipeline_by_mnemonic: ClassVar[
        dict[Optional[str], dict[str, Optional[LlvmInstructionType]]]
    ] = {}

    @classmethod
    def lookup(
        cls, instruction: Optional[str], gpu_arch: Optional[str] = None
    ) -> Optional[LlvmInstructionType]:
        """Return the instruction type that the compiler assigns to a disassembled
        instruction, such as VALU or VMEM.

        The type is a property of the instruction itself, so it applies to every
        disassembled line, not only the offsets PC sampling landed on. Returns
        None for a mnemonic no prefix matches, leaving the type unset rather than
        guessing.
        """
        if not instruction:
            return None
        arch = canonical_config_arch(gpu_arch)
        if arch not in cls.pipeline_by_prefix:
            cls._load_arch(arch)
        # Every instruction line of every kernel comes through here, so each
        # mnemonic is searched for once and answered from memory after that.
        answers = cls.pipeline_by_mnemonic[arch]
        mnemonic = instruction.split(maxsplit=1)[0]
        if mnemonic not in answers:
            answers[mnemonic] = cls._search(arch, mnemonic)
        return answers[mnemonic]

    @classmethod
    def _search(
        cls, arch: Optional[str], mnemonic: str
    ) -> Optional[LlvmInstructionType]:
        """Return the type of the longest prefix the mnemonic starts with."""
        prefixes = cls.pipeline_by_prefix[arch]
        for length in cls.prefix_lengths[arch]:
            if length > len(mnemonic):
                continue
            pipeline = prefixes.get(mnemonic[:length])
            if pipeline is not None:
                return pipeline
        return None

    @classmethod
    def _load_arch(cls, arch: Optional[str]) -> None:
        """Build one architecture's prefix table from the generated file."""
        document = cls.load()
        # An override replaces the prefix it names. A longer prefix still wins,
        # so the default table can be more specific than an override.
        groups = [
            document.get("pipelines") or {},
            (document.get("arch_overrides") or {}).get(arch) or {},
        ]
        # A name outside LlvmInstructionType raises ValueError: the generator and
        # the enum must agree.
        prefixes = {
            prefix: LlvmInstructionType(pipeline)
            for group in groups
            for pipeline, group_prefixes in group.items()
            for prefix in group_prefixes
        }
        cls.pipeline_by_prefix[arch] = prefixes
        cls.prefix_lengths[arch] = sorted(
            {len(prefix) for prefix in prefixes}, reverse=True
        )
        cls.pipeline_by_mnemonic[arch] = {}

    @staticmethod
    def load() -> dict[str, Any]:
        """Read the generated file, or nothing when it is not installed."""
        path = config.instruction_pipelines_path
        if not path.is_file():
            return {}
        # The C loader is faster and ships with PyYAML wherever libyaml is.
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        return yaml.load(path.read_text(encoding="utf-8"), Loader=loader) or {}
