# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from utils.logger import console_debug, console_error, console_warning
from vendored import yaml

# The data types a roofline ceiling can have, in plot order.
ROOFLINE_DATA_TYPES = (
    "FP4",
    "FP6",
    "FP8",
    "MXFP8",
    "FP16",
    "BF16",
    "FP32",
    "FP64",
    "I8",
    "I32",
    "I64",
)
# The matrix instruction types; a roofline block lists its matrix data types under the
# lowercase name, e.g. "mfma".
ROOFLINE_MATRIX_TYPES = ("MFMA", "WMMA")


def roofline_column(data_type: str, unit: str) -> str:
    """Return the roofline.csv column of a ceiling.

    unit is "bandwidth", "valu", or a matrix type ("MFMA", "WMMA"). For example
    ("HBM", "bandwidth") -> "HBMBw", ("FP16", "valu") -> "FP16Flops",
    ("MXFP8", "MFMA") -> "MFMAMXF8Flops", ("I8", "WMMA") -> "WMMAI8Ops".
    """
    if unit == "bandwidth":
        return f"{data_type}Bw"
    suffix = "Ops" if data_type.startswith("I") else "Flops"
    if unit == "valu":
        return f"{data_type}{suffix}"
    return f"{unit}{data_type.replace('FP', 'F')}{suffix}"


# ----------------------------
# Data Class handling to preserve the hierarchical gpu information
# ----------------------------


class MIGPUSpecs:
    _instance: Optional["MIGPUSpecs"] = None

    _gpu_series_dict: Dict[str, str] = {}  # key: gpu_arch
    _gpu_model_dict: Dict[str, List[str]] = {}  # key: gpu_arch
    _num_xcds_dict: Dict[str, Dict[str, int]] = {}  # key: gpu_model
    _chip_id_dict: Dict[int, str] = {}  # key: chip_id (int)
    _perfmon_config: Dict[str, Any] = {}  # key: gpu_arch
    # key: gpu_arch, GL2C channels (arch default)
    _l2_banks_dict: Dict[str, int] = {}
    # key: gpu_arch, the arch's entry in mi_gpu_spec.yaml
    _arch_entries: Dict[str, Dict[str, Any]] = {}

    # key: gpu_model, identifies die specs, and allows for reverse search of gpu arch
    # and gpu series by model identifier
    _gpu_design: Dict[str, Dict[str, Any]] = {}

    # key: gpu_arch, used for gpu archs containing only one gpu model and
    # thus one compute partition
    _gpu_arch_to_compute_partition_dict: Dict[str, Dict[str, int]] = {}

    _all_gpu_models: List[str] = []

    # gpu_archs marked experimental: true, usable only with --experimental
    _experimental_archs: Set[str] = set()

    # gpu_archs marked sdk_counter_definitions: true
    _sdk_counter_definition_archs: Set[str] = set()

    # key: gpu_arch, the arch's roofline block; only archs with a roofline benchmark
    _roofline: Dict[str, Dict[str, Any]] = {}
    # key: gpu_arch, the roofline.csv columns its benchmark measures
    _roofline_columns: Dict[str, FrozenSet[str]] = {}

    _initialized = False

    def __new__(cls) -> "MIGPUSpecs":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._initialize()
        return cls._instance

    @classmethod
    def _initialize(cls) -> None:
        if not cls._initialized:
            cls._parse_mi_gpu_spec()
            cls._initialized = True

    # ----------------------------
    # YAML Parsing and Data Handling
    # ----------------------------

    @classmethod
    def _load_yaml(cls, file_path: str) -> Dict[str, Any]:
        """
        Loads MI GPU YAML data /util into a Python dictionary.

        Args:
            file_path (str): The path to the YAML file.

        Returns:
            Dict[str, Any]: Parsed YAML data as a nested dictionary.
                            Exit with console error if an error occurs.
        """

        console_debug("mi_gpu_spec", "[load_yaml]")
        with open(file_path, encoding="utf-8") as file:
            data = yaml.safe_load(file)
            return data or {}

    @classmethod
    def _parse_mi_gpu_spec(cls) -> None:
        """
        Parse out mi gpu data from yaml file and store in memory.
        MI GPUs
        |-- series
            |-- architecture (list)
                    |-- perfmon_config
                    |-- l2_banks (GL2C channels; arch default)
                    |-- lds_banks_per_cu (LDS banks per compute unit)
                    |-- pipes_per_gpu (scheduler pipes per GPU, CDNA)
                    |-- mem_data_rate (data transfers per memory clock)
                    |-- gpu model
                    |-- chip_ids
                        | -- physical
                        | -- virtual
                    |-- partition_mode
                        | -- compute partition mode
                        | -- memory partition mode
                    |-- design
                        | -- physical_aid (CDNA)
                        | -- logical_partitions_per_die (CDNA)
                        | -- memory_levels
                        | -- l2_banks (per-SKU override)
                    |-- roofline: what the roofline benchmark measures
                    |-- experimental: needs --experimental to profile or analyze
                    |-- sdk_counter_definitions: profile with the counter
                        definitions that rocprofiler-sdk ships (default: false)
        """

        current_dir = Path(__file__).parent
        yaml_file_path = current_dir / "mi_gpu_spec.yaml"

        # Load the YAML data
        yaml_data = cls._load_yaml(yaml_file_path)

        for series in yaml_data.get("mi_gpu_spec", []):
            curr_gpu_series = series.get("gpu_series")
            if not curr_gpu_series:
                continue

            console_debug(
                "mi_gpu_spec",
                f"[parse_mi_gpu_spec] Processing series: {curr_gpu_series}",
            )

            for archs in series.get("gpu_archs", []):
                curr_gpu_arch = archs.get("gpu_arch")

                cls._gpu_series_dict[curr_gpu_arch] = curr_gpu_series
                cls._arch_entries[curr_gpu_arch] = archs
                if archs.get("experimental"):
                    cls._experimental_archs.add(curr_gpu_arch)
                if archs.get("sdk_counter_definitions", False):
                    cls._sdk_counter_definition_archs.add(curr_gpu_arch)
                cls._perfmon_config[curr_gpu_arch] = archs.get("perfmon_config", {})
                if "l2_banks" in archs:
                    cls._l2_banks_dict[curr_gpu_arch] = int(archs["l2_banks"])
                cls._gpu_model_dict[curr_gpu_arch] = []
                if "roofline" in archs:
                    cls._roofline[curr_gpu_arch] = archs["roofline"]

                for models in archs.get("models", []):
                    curr_gpu_model = models["gpu_model"]

                    cls._all_gpu_models.append(curr_gpu_model)
                    cls._gpu_model_dict[curr_gpu_arch].append(curr_gpu_model)
                    cls._num_xcds_dict[curr_gpu_model] = (
                        models
                        .get("partition_mode", {})
                        .get("compute_partition_mode", {})
                        .get("num_xcds", {})
                    )

                    if "chip_ids" in models and "physical" in models["chip_ids"]:
                        cls._chip_id_dict[models["chip_ids"]["physical"]] = (
                            curr_gpu_model
                        )
                    if "chip_ids" in models and "virtual" in models["chip_ids"]:
                        cls._chip_id_dict[models["chip_ids"]["virtual"]] = (
                            curr_gpu_model
                        )

                    cls._gpu_design[curr_gpu_model] = models.get("design", {})
                    cls._gpu_design[curr_gpu_model]["gpu_arch"] = curr_gpu_arch
                    cls._gpu_design[curr_gpu_model]["gpu_series"] = curr_gpu_series

        cls._roofline_columns = {
            gpu_arch: cls._measured_roofline_columns(gpu_arch)
            for gpu_arch in cls._roofline
        }

        # detect gpu arch to compute partition relationships
        cls._populate_gpu_arch_to_compute_partition_dict()

    @classmethod
    def _populate_gpu_arch_to_compute_partition_dict(cls) -> None:
        """
        This creates a mapping of gpu_arch -> compute_partition for architectures
        where there's only one model (and therefore one partition configuration).
        """
        for gpu_arch, gpu_models in cls._gpu_model_dict.items():
            if len(gpu_models) == 1:
                single_model = gpu_models[0]
                compute_partition = cls._num_xcds_dict.get(single_model)

                if compute_partition is not None:
                    cls._gpu_arch_to_compute_partition_dict[gpu_arch] = (
                        compute_partition
                    )
                    console_debug(
                        f"[populate_single_arch_partition_dict] Single model "
                        f"arch found: {gpu_arch} -> {single_model} (partition:"
                        f" {compute_partition})"
                    )

    @classmethod
    def get_experimental_archs(cls) -> Set[str]:
        """Return the gpu_archs that need --experimental."""
        return cls._experimental_archs

    @classmethod
    def uses_sdk_counter_definitions(cls, gpu_arch: str) -> bool:
        """Return True if gpu_arch profiles with the counter definitions that
        rocprofiler-sdk ships instead of sdk_config.yaml."""
        return gpu_arch in cls._sdk_counter_definition_archs

    @classmethod
    def get_gpu_series_dict(cls) -> Dict[str, str]:
        if not cls._gpu_series_dict:
            console_error(
                "gpu_series_dict not yet populated, did you run parse_mi_gpu_spec()?",
                exit=False,
            )
        return cls._gpu_series_dict

    @classmethod
    def get_gpu_series(cls, gpu_arch: str) -> Optional[str]:
        if not cls._gpu_series_dict:
            console_error(
                "gpu_series_dict not yet populated, did you run parse_mi_gpu_spec()?",
                exit=False,
            )

        # Normalize the key by checking both the raw and lowercase versions
        gpu_series = cls._gpu_series_dict.get(gpu_arch) or cls._gpu_series_dict.get(
            gpu_arch.lower()
        )
        if gpu_series:
            return gpu_series.upper()

        console_warning(f"No matching gpu series found for gpu arch: {gpu_arch}")
        return None

    @classmethod
    def get_perfmon_config(cls, gpu_arch: str) -> Dict[Any, Any]:
        # Check that gpu_model_dict is populated first
        if not cls._perfmon_config:
            console_error(
                "gpu_model_dict not yet populated. Did you run parse_mi_gpu_spec()?"
            )

        return cls._perfmon_config.get(gpu_arch.lower(), {})

    @classmethod
    def get_gpu_model(
        cls, gpu_arch: Optional[str], chip_id: Optional[str] = None
    ) -> Optional[str]:
        if not gpu_arch and not chip_id:
            return None

        # Check that gpu_model_dict is populated first
        if not cls._gpu_model_dict:
            console_error(
                "gpu_model_dict not yet populated. Did you run parse_mi_gpu_spec()?"
            )
            return None

        gpu_arch_lower = gpu_arch.lower()

        # Handle gfx942 with chip_id mapping
        if gpu_arch_lower not in ("gfx908", "gfx90a"):
            if chip_id and chip_id.isdigit():
                chip_id_int = int(chip_id)
                if chip_id_int in cls._chip_id_dict:
                    gpu_model = cls._chip_id_dict[chip_id_int]
                else:
                    console_warning(f"No gpu model found for chip id: {chip_id}")
                    return None
            else:
                console_warning(f"No valid chip id provided: {chip_id}")
                return None

        # Otherwise use gpu_model_dict mapping for other mi architectures
        elif gpu_arch_lower in cls._gpu_model_dict:
            # NOTE: take the first element works for now
            gpu_models = cls._gpu_model_dict[gpu_arch_lower]
            if gpu_models:
                gpu_model = gpu_models[0]
            else:
                console_warning(f"No gpu models found for gpu arch: {gpu_arch_lower}")
                return None
        else:
            console_warning(f"No gpu model found for gpu arch: {gpu_arch_lower}")
            return None

        return gpu_model.upper() if gpu_model else None

    @classmethod
    def set_default_gpu_settings(
        cls,
        gpu_arch: Optional[str],
        gpu_model: Optional[str],
        compute_partition: Optional[str],
    ) -> int:
        """
        Set default GPU settings when model is unknown or cannot be
        determined. NOTE: This is a fallback to gfx942 settings -
        consider making this architecture-specific.
        """

        DEFAULT_COMPUTE_PARTITION = "SPX"
        DEFAULT_NUM_XCD = 8
        console_warning(
            "Unable to determine xcd count from:\n\t"
            f'GPU arch: "{gpu_arch}", model: "{gpu_model}",\n\t'
            f'partition: "{compute_partition}"'
        )
        console_warning(
            f"Applying default gfx942 settings:\n"
            f"\t- Compute partition: {DEFAULT_COMPUTE_PARTITION}\n"
            f"\t- Number of XCDs: {DEFAULT_NUM_XCD}"
        )

        return DEFAULT_NUM_XCD

    @classmethod
    def is_partition_supported(
        cls, gpu_arch: Optional[str], gpu_model: Optional[str]
    ) -> bool:
        """Return True if the GPU supports compute partitions."""
        try:
            partition_supported_series = {"mi300", "mi350", "gfx1250_series"}
            if bool(gpu_arch):
                series = cls.get_gpu_series(gpu_arch.lower().strip())
            elif bool(gpu_model):
                series = cls._gpu_design[gpu_model.lower().strip()]["gpu_series"]
            return series.lower() in partition_supported_series
        except Exception:
            return False

    @classmethod
    def get_num_xcds(
        cls,
        gpu_arch: Optional[str] = None,
        gpu_model: Optional[str] = None,
        compute_partition: Optional[str] = None,
    ) -> int:
        """
        Retrieve the number of XCDs based on GPU architecture, model,
        and compute partition.

        Priority order:
        1. Legacy GPU check (returns 1 XCD for older architectures/models)
        2. Architecture-based lookup (preferred)
        3. Model + partition-based lookup (fallback)
        4. Default settings (last resort)
        """

        # Normalize inputs to lowercase for consistent comparison
        gpu_arch_norm = gpu_arch.lower().strip() if gpu_arch else ""
        gpu_model_norm = gpu_model.lower().strip() if gpu_model else ""
        partition_norm = compute_partition.lower().strip() if compute_partition else ""

        # 1. Return 1 XCDs for archs/models not supporting compute partition
        # NOTE: gpu arch is enough to verify this logic, gpu model is used as a backup.
        if not cls.is_partition_supported(
            gpu_arch=gpu_arch_norm, gpu_model=gpu_model_norm
        ):
            return 1

        # 2. Try architecture-based lookup first (preferred method)
        if gpu_arch_norm and gpu_arch_norm in cls._gpu_arch_to_compute_partition_dict:
            arch_dict = cls._gpu_arch_to_compute_partition_dict[gpu_arch_norm]
            if partition_norm and partition_norm in arch_dict:
                num_xcds = arch_dict[partition_norm]
                if num_xcds is not None:
                    return num_xcds
            else:
                console_warning(
                    f"No compute partition data found for "
                    f"architecture: {gpu_arch.upper() if gpu_arch else None}"
                )

        # 3. Fall back to model + partition-based lookup
        if gpu_model_norm:
            # Validate XCD dictionary is populated
            if not cls._num_xcds_dict:
                console_error(
                    "mi300_num_xcds_dict not populated. "
                    "Did you run parse_mi_gpu_spec()?"
                )
            elif gpu_model_norm not in cls._num_xcds_dict:
                console_warning(
                    f"Unknown gpu model provided for num xcds lookup: {gpu_model}."
                )
            else:
                model_dict = cls._num_xcds_dict[gpu_model_norm]

                if not partition_norm:
                    console_warning(
                        "No compute partition provided for model-based lookup"
                    )
                elif partition_norm not in model_dict:
                    console_warning(
                        f"Unknown compute partition: "
                        f"{compute_partition} for model: {gpu_model}"
                    )
                else:
                    num_xcds = model_dict[partition_norm]
                    if num_xcds is not None:
                        return num_xcds
                    else:
                        console_warning(
                            "Unknown compute partition found "
                            f"for {compute_partition} / {gpu_model}"
                        )

        else:
            console_warning("No gpu model provided for num xcds lookup.")

        # 4. Last resort: use default settings
        return cls.set_default_gpu_settings(gpu_arch, gpu_model, compute_partition)

    @classmethod
    def get_num_dies(cls, gpu_model: str) -> int:
        """
        Some CDNA models have larger physical AIDs that software divides into
        distinct logical AID partitions. Models without these keys (including
        single-die gfx115x) resolve to a single die.
        """
        design = cls._gpu_design.get(gpu_model.lower(), {})
        return design.get("physical_aid", 1) * design.get(
            "logical_partitions_per_die", 1
        )

    @classmethod
    def get_memory_levels(cls, gpu_model: str) -> List[str]:
        """
        Return a list of the cache and memory levels supported by the specific gpu model
        """
        return cls._gpu_design.get(gpu_model.lower(), {}).get("memory_levels", [])

    @classmethod
    def get_l2_banks(
        cls, gpu_arch: Optional[str], gpu_model: Optional[str]
    ) -> Optional[int]:
        """Return GL2C channels from mi_gpu_spec.yaml.

        Prefers design.l2_banks on the model. Falls back to the arch default.
        """
        if gpu_model:
            model_key = gpu_model.lower().strip()
            model_value = cls._gpu_design.get(model_key, {}).get("l2_banks")
            if model_value is not None:
                return int(model_value)

        if not gpu_arch:
            return None

        arch_key = gpu_arch.lower().strip()
        arch_value = cls._l2_banks_dict.get(arch_key)
        if arch_value is None:
            return None

        console_debug(
            "mi_gpu_spec",
            f"Using arch default l2_banks={arch_value} for "
            f"{gpu_arch}" + (f" / {gpu_model}" if gpu_model else ""),
        )
        return arch_value

    @classmethod
    def get_arch_value(cls, gpu_arch: str, key: str) -> Optional[int]:
        """Return the number under key for gpu_arch in mi_gpu_spec.yaml, if any."""
        return cls._arch_entries.get(gpu_arch, {}).get(key)

    @classmethod
    def get_chip_id_dict(cls) -> Dict[int, str]:
        return cls._chip_id_dict

    @classmethod
    def get_num_xcds_dict(cls) -> Dict[str, Dict[str, int]]:
        return cls._num_xcds_dict

    @classmethod
    def get_all_gpu_models(cls) -> list:
        return cls._all_gpu_models

    @classmethod
    def get_roofline_archs(cls) -> Tuple[str, ...]:
        """Return the archs the roofline benchmark runs on."""
        return tuple(cls._roofline)

    @classmethod
    def get_roofline_matrix_type(cls, gpu_arch: str) -> str:
        """Return gpu_arch's matrix instruction type, "MFMA" or "WMMA"."""
        roofline = cls._roofline[gpu_arch]
        return next(t for t in ROOFLINE_MATRIX_TYPES if t.lower() in roofline)

    @classmethod
    def get_roofline_bandwidth(cls, gpu_arch: str) -> Tuple[str, ...]:
        """Return the memory levels with a measured bandwidth ceiling on gpu_arch."""
        return tuple(cls._roofline.get(gpu_arch, {}).get("bandwidth", []))

    @classmethod
    def get_roofline_data_types(
        cls, gpu_arch: str
    ) -> Tuple[Tuple[str, bool, bool], ...]:
        """Return (data type, has VALU ceiling, has matrix ceiling) for each data type
        measured on gpu_arch, in plot order. Mixed-precision matrix types such as F6F4
        are left out: the roofline does not plot them."""
        valu = cls._roofline_list(gpu_arch, "valu")
        matrix = cls._roofline_list(gpu_arch, "matrix")
        return tuple(
            (data_type, data_type in valu, data_type in matrix)
            for data_type in ROOFLINE_DATA_TYPES
            if data_type in valu or data_type in matrix
        )

    @classmethod
    def get_roofline_columns(cls, gpu_arch: str) -> FrozenSet[str]:
        """Return the roofline.csv columns measured on gpu_arch; none for an arch
        without a roofline benchmark, such as gfx908."""
        return cls._roofline_columns.get(gpu_arch, frozenset())

    @classmethod
    def get_all_roofline_columns(cls) -> FrozenSet[str]:
        """Return every roofline.csv column name of a known memory level or data type,
        whether or not an arch measures it, so analyze can default each to NaN."""
        levels = cls._all_memory_levels()
        mixed = {
            data_type
            for gpu_arch in cls._roofline
            for data_type in cls._roofline_list(gpu_arch, "mixed")
        }
        return frozenset({
            *(roofline_column(level, "bandwidth") for level in levels),
            *(roofline_column(dt, "valu") for dt in ROOFLINE_DATA_TYPES),
            *(
                roofline_column(dt, matrix_type)
                for matrix_type in ROOFLINE_MATRIX_TYPES
                for dt in (*ROOFLINE_DATA_TYPES, *sorted(mixed))
            ),
        })

    @classmethod
    def get_roofline_test_column(cls, test: str) -> str:
        """Return the roofline.csv column a benchmark test writes, e.g. "HBM" ->
        "HBMBw", "F16" -> "FP16Flops", "MFMA-F16" -> "MFMAF16Flops"."""
        if "-" in test:
            matrix_type, name = test.split("-", 1)
            return roofline_column(name, matrix_type)
        if test in cls._all_memory_levels():
            return roofline_column(test, "bandwidth")
        data_type = f"FP{test[1:]}" if test.startswith("F") else test
        return roofline_column(data_type, "valu")

    @classmethod
    def _roofline_list(cls, gpu_arch: str, key: str) -> Tuple[str, ...]:
        """Return a list of gpu_arch's roofline block; "matrix" and "mixed" read the
        key of the arch's matrix type, e.g. "mfma" and "mfma_mixed"."""
        roofline = cls._roofline.get(gpu_arch, {})
        if key in ("matrix", "mixed"):
            if not roofline:
                return ()
            prefix = cls.get_roofline_matrix_type(gpu_arch).lower()
            key = prefix if key == "matrix" else f"{prefix}_mixed"
        return tuple(roofline.get(key, []))

    @classmethod
    def _all_memory_levels(cls) -> Set[str]:
        return {
            level
            for design in cls._gpu_design.values()
            for level in design.get("memory_levels", [])
        }

    @classmethod
    def _measured_roofline_columns(cls, gpu_arch: str) -> FrozenSet[str]:
        matrix_type = cls.get_roofline_matrix_type(gpu_arch)
        bandwidth = cls.get_roofline_bandwidth(gpu_arch)
        valu = cls._roofline_list(gpu_arch, "valu")
        matrix = cls._roofline_list(gpu_arch, "matrix")
        matrix += cls._roofline_list(gpu_arch, "mixed")
        return frozenset({
            *(roofline_column(level, "bandwidth") for level in bandwidth),
            *(roofline_column(dt, "valu") for dt in valu),
            *(roofline_column(dt, matrix_type) for dt in matrix),
        })


# pre-initialize the instance when module loads
mi_gpu_specs = MIGPUSpecs()
