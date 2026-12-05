###############################################################################
# MIT License
#
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
###############################################################################


__all__ = [
    "RocpdImportData",
    "connect",
    "supported",
    "load_schema",
    "query_supported_schema_versions",
    "schema_version",
    "output_config",
    "read_agents",
    "read_nodes",
    "read_processes",
    "read_threads",
    "isa_decoder",
    "code_object_content_hash",
    "pc_sampling_instruction_type_name",
    "pc_sampling_instruction_not_issued_reason_name",
    "format_path",
    "write_perfetto",
    "Agent",
    "Node",
    "Process",
    "Thread",
    "schema_jinja_variables",
    "metadata",
    "agent_indexing",
    "sql_engine",
    "sql_option",
    "sql_schema",
]

import os
import sqlite3

# ---------------------------------------------------------------------------
# Pure-python schema loading (mirrors rocpd_sql_load_schema and
# rocpd_query_supported_schema_versions in librocprofiler-sdk-rocpd). These are
# defined at module scope so they can be compared against libpyrocpd in tests.
# ---------------------------------------------------------------------------

# values of sql_schema enum -> key in versions.yml
_SCHEMA_KIND_KEYS = {
    1: "rocpd_tables",
    2: "rocpd_indexes",
    3: "rocpd_views",
    4: "rocpd_data_views",
    5: "rocpd_summary_views",
    6: "rocpd_metadata",
}

_SQLITE3_PRAGMA_FOREIGN_KEYS = 0x02


def _version_tuple(version):
    """Convert str / schema_version-like / (major, minor, patch) into a tuple of ints."""
    if isinstance(version, str):
        parts = [int(x) for x in version.split(".") if x != ""][:3]
        return tuple(parts + [0] * (3 - len(parts)))
    if hasattr(version, "major"):
        return (int(version.major), int(version.minor), int(version.patch))
    return tuple(int(x) for x in version)


def _find_share_path():
    """Locate <prefix>/share/rocprofiler-sdk-rocpd relative to this file."""
    from pathlib import Path

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "share" / "rocprofiler-sdk-rocpd"
        if (candidate / "versions.yml").exists():
            return str(candidate)
    return ""


def _schema_search_paths(hints=None):
    paths = [str(x) for x in (hints or [])]
    paths += os.environ.get("ROCPD_SCHEMA_PATH", "").split(":")
    paths += [_find_share_path()]
    return [p for p in paths if p]


def _load_version_file_map(paths):
    """Returns {version_str: {kind_key: relative_file}} from the first versions.yml found."""
    import yaml

    for itr in paths:
        fpath = os.path.join(itr, "versions.yml")
        if os.path.exists(fpath):
            with open(fpath, "r") as f:
                data = yaml.safe_load(f)
            result = {}
            for entry in data["rocprofiler-sdk-rocpd"]["rocpd_schemas"]:
                version = str(entry["version"])
                result[version] = {
                    key: entry[key] for key in _SCHEMA_KIND_KEYS.values() if key in entry
                }
            return result
    return {}


def _py_query_supported_schema_versions(engine=1, schema_path_hints=None):
    """Returns sorted list of (major, minor, patch) tuples."""
    if int(engine) != 1:
        raise RuntimeError("unsupported rocpd SQL engine")
    vmap = _load_version_file_map(_schema_search_paths(schema_path_hints))
    return sorted(_version_tuple(v) for v in vmap)


def _py_load_schema(engine, kind, options, version, variables):
    """Pure-python equivalent of libpyrocpd.load_schema."""
    if int(engine) != 1:
        raise RuntimeError("unsupported rocpd SQL engine")

    paths = _schema_search_paths()
    vmap = _load_version_file_map(paths)
    if not vmap:
        raise RuntimeError("rocpd schema versions.yml not found")

    vtuple = _version_tuple(version)
    if vtuple == (0, 0, 0):
        vtuple = max(_version_tuple(v) for v in vmap)
    vkey = ".".join(str(x) for x in vtuple)
    if vkey not in vmap:
        raise RuntimeError(f"rocpd schema version {vkey} is not supported")

    kind_key = _SCHEMA_KIND_KEYS.get(int(kind))
    if kind_key is None or kind_key not in vmap[vkey]:
        raise RuntimeError(f"rocpd schema kind {kind} not available for version {vkey}")

    contents = None
    for itr in paths:
        fpath = os.path.join(itr, vmap[vkey][kind_key])
        if os.path.exists(fpath):
            with open(fpath, "r") as f:
                contents = f.read()
            break
    if not contents:
        raise RuntimeError(f"rocpd schema file for {kind_key} {vkey} not found or empty")

    if int(options) & _SQLITE3_PRAGMA_FOREIGN_KEYS:
        contents = "PRAGMA foreign_keys = ON;\n\n" + contents

    uuid = getattr(variables, "uuid", None)
    if uuid is not None:
        uuid = str(uuid)
        if uuid and not uuid.startswith("_"):
            uuid = "_" + uuid
        uuid = uuid.replace("-", "_")
        contents = contents.replace("{{uuid}}", uuid)

    guid = getattr(variables, "guid", None)
    substitutions = {
        "{{guid}}": None if guid is None else str(guid),
        "{{schema_version}}": vkey,
        "{{schema_version_major}}": str(vtuple[0]),
        "{{schema_version_minor}}": str(vtuple[1]),
        "{{schema_version_patch}}": str(vtuple[2]),
    }
    for key, value in substitutions.items():
        if value is not None:
            contents = contents.replace(key, value)

    return contents


# ---------------------------------------------------------------------------
# Pure-python path formatting (mirrors tool::format_path and tool::output_keys in
# source/lib/output/format_path.cpp and output_key.cpp). The %argv%, %argt%, %args%
# and %argN% keys are intentionally not supported.
# ---------------------------------------------------------------------------

_MPI_SIZE_ENV_VARS = [
    "MPI_SIZE",  # most generic to most runtime-specific
    "MPI_LOCALNRANKS",
    "MPI_NRANKS",
    "OMPI_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "SLURM_NTASKS",
    "PBS_O_TASKNUM",
]

_MPI_RANK_ENV_VARS = [
    "MPI_RANK",  # most generic to most runtime-specific
    "MPI_LOCALRANKID",
    "MPI_RANKID",
    "OMPI_COMM_WORLD_RANK",
    "MV2_COMM_WORLD_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
    "PBS_NODENUM",
]

_LAUNCH_TIME = None


def _env_int(name, default):
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _mpi_value(selector_var, candidates, default):
    # rocprofv3 can specify which environment variable holds the value
    selected = os.environ.get(selector_var, "")
    if selected:
        if selected not in os.environ:
            raise RuntimeError(
                f"Environment variable {selector_var} is set to '{selected}', "
                f"but '{selected}' is not set in the environment"
            )
        return _env_int(selected, default)

    # variables towards the end of the list override preceding ones
    value = default
    for name in candidates:
        if name:
            value = _env_int(name, value)
    return value


def _mpi_size():
    return _mpi_value("ROCPROF_MPI_SIZE_VAR", _MPI_SIZE_ENV_VARS, 0)


def _mpi_rank():
    return _mpi_value("ROCPROF_MPI_RANK_VAR", _MPI_RANK_ENV_VARS, 0)


def _num_siblings():
    ppid = os.getppid()
    try:
        with open(f"/proc/{ppid}/task/{ppid}/children") as f:
            return len([x for x in f.read().split() if x.isdigit() and int(x) > 0])
    except OSError:
        return 0


def _output_keys(tag):
    """Returns ordered list of (key, value): full keys first, then shorthands."""
    import socket
    import time

    global _LAUNCH_TIME
    if _LAUNCH_TIME is None:
        _LAUNCH_TIME = time.time()

    mpi_size = _mpi_size()
    mpi_rank = _mpi_rank()

    dmp_size = str(mpi_size if mpi_size > 0 else 1)
    dmp_rank = str(mpi_rank if mpi_rank > 0 else 0)
    pid = str(os.getpid())
    ppid = str(os.getppid())
    hostname = socket.gethostname()
    job_id = os.environ.get("SLURM_JOB_ID", "0")
    slurm_proc_id = os.environ.get("SLURM_PROCID", dmp_rank)

    uniq_id = pid
    if _env_int("SLURM_PROCID", -1) >= 0:
        uniq_id = slurm_proc_id
    elif mpi_size > 0 or mpi_rank >= 0:
        uniq_id = dmp_rank

    def _launch(fmt_var, default_fmt):
        fmt = os.environ.get(fmt_var, default_fmt)
        return time.strftime(fmt, time.localtime(_LAUNCH_TIME))

    full_keys = [
        ("tag", tag),
        ("hostname", hostname),
        ("pid", pid),
        ("ppid", ppid),
        ("pgid", str(os.getpgid(0))),
        ("psid", str(os.getsid(0))),
        ("psize", str(_num_siblings())),
        ("job", job_id),
        ("rank", slurm_proc_id),
        ("size", dmp_size),
        ("nid", uniq_id),
        ("cwd", os.getcwd()),
        ("launch_date", _launch("ROCPROF_DATE_FORMAT", "%F")),
        ("launch_time", _launch("ROCPROF_TIME_FORMAT", "%F_%H.%M")),
    ]

    keys = []
    for key, value in full_keys:
        keys.append(("%" + key + "%", value))
        keys.append(("{" + key + "}", value))

    # shorthands must come after the full keys, e.g. %p would otherwise match in %pgid%
    keys += [
        ("%h", hostname),
        ("%p", pid),
        ("%j", job_id),
        ("%r", slurm_proc_id),
        ("%s", dmp_size),
    ]
    return keys


def _sanitize_env_value(value):
    for ch in ("\t", " ", "/"):
        value = value.lstrip(ch)
        value = value.replace(ch, "_")
    return value


_ENV_PATTERNS = [
    r"%(?:env|ENV)\{([A-Z0-9_]+)\}%",
    r"\$(?:env|ENV)\{([A-Z0-9_]+)\}",
    r"%q\{([A-Z0-9_]+)\}%?",
]


def _format_path_once(path, keys):
    import re

    for key, value in keys:
        # a value containing its own key would be substituted forever
        if key in value:
            continue
        path = path.replace(key, value)

    for pattern in _ENV_PATTERNS:
        while True:
            matches = list(re.finditer(pattern, path))
            if not matches:
                break
            m = matches[-1]
            value = _sanitize_env_value(os.environ.get(m.group(1), ""))
            if m.group(0) in value:
                break
            path = path[: m.start()] + value + path[m.end() :]

    return path


def _py_format_path(path, tag=None):
    """Pure-python equivalent of libpyrocpd.format_path."""
    if "%" not in path and "{" not in path and "$" not in path:
        return path

    if tag is None:
        import sys

        tag = os.path.basename(sys.executable)

    keys = _output_keys(tag)
    # native format_path repeats until the result is stable
    for _ in range(100):
        updated = _format_path_once(path, keys)
        if updated == path:
            break
        path = updated
    return path


_ROCPD_DISABLE_BINDINGS = os.environ.get("ROCPD_DISABLE_BINDINGS", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

try:
    # support disabling the python bindings via environment variable
    if _ROCPD_DISABLE_BINDINGS:
        raise ImportError(
            "rocpd python bindings explicitly disabled via ROCPD_DISABLE_BINDINGS"
        )

    # import the compiled pybind11 extensions
    from . import libpyrocpd

    def supported():
        """Check if the rocpd python bindings are available."""
        return True

    # classes defined by the bindings
    RocpdImportData = libpyrocpd.RocpdImportData
    output_config = libpyrocpd.output_config
    schema_jinja_variables = libpyrocpd.schema_jinja_variables
    schema_version = libpyrocpd.schema_version
    metadata = libpyrocpd.metadata
    Thread = libpyrocpd.Thread
    Process = libpyrocpd.Process
    Node = libpyrocpd.Node
    Agent = libpyrocpd.Agent

    # enumerations defined by the bindings
    agent_indexing = libpyrocpd.agent_indexing
    sql_option = libpyrocpd.sql_option
    sql_schema = libpyrocpd.sql_schema
    sql_engine = libpyrocpd.sql_engine

    # functions defined by the bindings
    connect = libpyrocpd.connect
    format_path = libpyrocpd.format_path
    read_agents = libpyrocpd.read_agents
    read_nodes = libpyrocpd.read_nodes
    read_processes = libpyrocpd.read_processes
    read_threads = libpyrocpd.read_threads
    write_perfetto = libpyrocpd.write_perfetto
    load_schema = libpyrocpd.load_schema
    query_supported_schema_versions = libpyrocpd.query_supported_schema_versions

    # PC sampling post-processing (the enum-name lookups are optional in older builds)
    isa_decoder = libpyrocpd.isa_decoder
    code_object_content_hash = libpyrocpd.code_object_content_hash
    pc_sampling_instruction_type_name = getattr(
        libpyrocpd, "pc_sampling_instruction_type_name", None
    )
    pc_sampling_instruction_not_issued_reason_name = getattr(
        libpyrocpd, "pc_sampling_instruction_not_issued_reason_name", None
    )

except ImportError as e:
    if not _ROCPD_DISABLE_BINDINGS:
        import warnings

        warnings.warn(f"Failed to import rocpd python bindings: {e}")

    from typing import Any, Iterator, List, Mapping, Optional, Sequence, Type, Union
    import enum

    def supported():
        """Check if the rocpd python bindings are available."""
        return False

    # Function for connecting to the database
    connect = sqlite3.connect

    class schema_version:
        def __init__(self, *args):
            if len(args) == 0:
                self.major, self.minor, self.patch = 0, 0, 0
            elif len(args) == 3:
                self.major = int(args[0])
                self.minor = int(args[1])
                self.patch = int(args[2])
            elif len(args) == 1:
                version = args[0]
                if isinstance(version, str):
                    parts = version.split(".")
                    self.major = int(parts[0]) if len(parts) > 0 else 0
                    self.minor = int(parts[1]) if len(parts) > 1 else 0
                    self.patch = int(parts[2]) if len(parts) > 2 else 0
                elif isinstance(version, schema_version):
                    self.major = version.major
                    self.minor = version.minor
                    self.patch = version.patch
                else:
                    self.major = version.major
                    self.minor = version.minor
                    self.patch = version.patch
            else:
                raise TypeError(
                    f"schema_version() takes 0, 1, or 3 arguments ({len(args)} given)"
                )

        def __str__(self):
            return f"{self.major}.{self.minor}.{self.patch}"

        def __repr__(self):
            return f"schema_version({self.major}, {self.minor}, {self.patch})"

        def _as_tuple(self):
            return (self.major, self.minor, self.patch)

        @staticmethod
        def _to_tuple(obj):
            if hasattr(obj, "_as_tuple"):
                return obj._as_tuple()
            if all(hasattr(obj, attr) for attr in ("major", "minor", "patch")):
                # e.g. a native libpyrocpd.schema_version
                return (obj.major, obj.minor, obj.patch)
            return None

        def __eq__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() == other

        def __ne__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() != other

        def __lt__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() < other

        def __gt__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() > other

        def __le__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() <= other

        def __ge__(self, other):
            other = self._to_tuple(other)
            return NotImplemented if other is None else self._as_tuple() >= other

        __hash__ = None

    class RocpdImportData:
        """Fallback class replicating the interface of libpyrocpd.RocpdImportData."""

        _SchemaVersion = schema_version

        def __init__(
            self,
            connection=None,
            databases=(),
            schema_version=None,
            supported_features=(),
        ):
            if connection is None:
                self.connection = None
                self.databases = []
                self.schema_version = self._SchemaVersion()
                self.supported_features = []
            elif isinstance(connection, RocpdImportData):
                assert (
                    not databases
                ), f"Copy __init__ should not pass list of databases: {databases}"
                self.connection = connection.connection
                self.databases = connection.databases[:]
                self.schema_version = connection.schema_version
                self.supported_features = list(connection.supported_features)
            else:
                if not isinstance(connection, sqlite3.Connection):
                    raise TypeError(
                        "RocpdImportData cannot be constructed from provided Python object "
                        f"of type {type(connection).__name__} (databases: {databases})"
                    )
                self.connection = connection
                self.databases = (
                    list(databases)
                    if isinstance(databases, (list, tuple))
                    else [databases]
                )
                self.schema_version = (
                    schema_version
                    if schema_version is not None
                    else self._SchemaVersion()
                )
                self.supported_features = list(supported_features)

        def empty(self):
            return not self.connection or not self.databases

        def size(self):
            return len(self.databases) if self.connection else 0

        def __len__(self):
            return self.size()

    def _unsupported_function(*args, **kwargs):
        raise RuntimeError("function requires rocpd Python bindings")

    def format_path(path, tag=None):
        """Fallback for libpyrocpd.format_path: resolve output keys in filepath."""
        return _py_format_path(path, tag)

    class agent_indexing(enum.IntEnum):
        node = 0
        logical_node = 1
        logical_node_type = 2

    class sql_engine(enum.IntEnum):
        sqlite3 = 1  # ROCPD_SQL_ENGINE_SQLITE3

    class sql_schema(enum.IntEnum):
        rocpd_tables = 1
        rocpd_indexes = 2
        rocpd_views = 3
        data_views = 4
        summary_views = 5
        rocpd_metadata = 6

    class sql_option(enum.IntEnum):
        none = 0
        sqlite3_pragma_foreign_keys = 0x02

    class output_config:
        def __init__(self):
            self.output_path = "%cwd%"
            self.output_file = "%hostname%/%pid%"
            self.tmp_directory = self.output_path
            self.csv = False
            self.pftrace = False
            self.otf2 = False
            self.kernel_rename = False
            self.group_by_queue = False
            self.annotate_args = False
            self.annotate_kfd = False
            self.annotate_pmc = False
            self.agent_index_value = agent_indexing.logical_node
            self.perfetto_shmem_size_hint = 64
            self.perfetto_buffer_size = 1 * 1024 * 1024
            self.perfetto_backend = "inprocess"
            self.perfetto_buffer_fill_policy = "discard"

    class schema_jinja_variables:
        def __init__(self):
            self.uuid = None
            self.guid = None

    class RocpdNamespace:
        def __init__(self, data: dict, allowed_data: Optional[dict] = None):
            """Initialize the RocpdNamespace with data and optional allowed_data filter."""
            if not isinstance(data, dict):
                raise TypeError("Expected a dict")

            if allowed_data is not None:
                for attr in allowed_data.values():
                    setattr(self, attr, None)

            for k, v in data.items():
                if allowed_data is None:
                    setattr(self, k, v)
                elif k in allowed_data:
                    setattr(self, allowed_data[k], v)
                elif k == "extdata":
                    import json

                    jdata = json.loads(v) if v else {}
                    if isinstance(jdata, dict):
                        for jk, jv in jdata.items():
                            if jk in allowed_data and jk not in data:
                                setattr(self, allowed_data[jk], jv)

        def __repr__(self):
            return f"{self.__class__.__name__}({self.__dict__})"

    class Agent(RocpdNamespace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class Node(RocpdNamespace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class Process(RocpdNamespace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class Thread(RocpdNamespace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # mirror the native thread loader in source/types.hpp
            tid = getattr(self, "tid", None)
            if not getattr(self, "name", None):
                self.name = f"Thread {tid}"
            if (
                tid is not None
                and tid == getattr(self, "pid", None)
                and "[main]" not in self.name
            ):
                self.name += " [main]"

    # deprecated aliases, remove in next major version
    agent = Agent
    node = Node
    process = Process
    thread = Thread
    # purposely omit nid alias for Node, it will be removed in next major version

    def write_perfetto(*args, **kwargs):
        raise RuntimeError(
            "pftrace output requires the rocpd Python bindings (libpyrocpd); "
            "rebuild with the bindings"
        )

    _PC_SAMPLING_UNSUPPORTED = (
        "PC-sampling ISA decoding requires the rocpd Python bindings (libpyrocpd)"
    )

    def code_object_content_hash(*args, **kwargs):
        raise RuntimeError(_PC_SAMPLING_UNSUPPORTED)

    class isa_decoder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(_PC_SAMPLING_UNSUPPORTED)

    class metadata:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "rocpd metadata requires the rocpd Python bindings (libpyrocpd)"
            )

    # enum-name lookups are unavailable: decoded views report NULL names
    pc_sampling_instruction_type_name = None
    pc_sampling_instruction_not_issued_reason_name = None

    def query_supported_schema_versions(engine=sql_engine.sqlite3, schema_path_hints=()):
        """Return supported rocpd SQL schema versions as a list of schema_version."""
        return [
            schema_version(*itr)
            for itr in _py_query_supported_schema_versions(engine, schema_path_hints)
        ]

    def load_schema(engine, kind, options, version, variables):
        """Return the rocpd SQL schema text for the given kind and version."""
        return _py_load_schema(engine, kind, options, version, variables)

    def _query_as_objects(
        conn,
        query: str,
        params: Optional[Union[Sequence[Any], Mapping[str, Any]]] = None,
        factory: Type[RocpdNamespace] = RocpdNamespace,
        allowed_data: Optional[dict] = None,
    ) -> Iterator[RocpdNamespace]:
        """
        Execute `query` and yield one `factory(dict)` per row without altering `conn.row_factory`.
        """
        conn = getattr(conn, "connection", conn)
        cur = conn.execute(query, params or [])
        cols = [d[0] for d in cur.description]
        for row in cur:
            # row is a tuple; pair with column names
            data = {col: row[i] for i, col in enumerate(cols)}
            yield factory(data=data, allowed_data=allowed_data)

    def _fetch_all_objects(
        conn,
        query: str,
        params: Optional[Union[Sequence[Any], Mapping[str, Any]]] = None,
        factory: Type[RocpdNamespace] = RocpdNamespace,
        allowed_data: Optional[dict] = None,
    ) -> List[RocpdNamespace]:
        """Return a list instead of a generator."""
        return list(
            _query_as_objects(
                conn, query, params=params, factory=factory, allowed_data=allowed_data
            )
        )

    def read_agents(conn, conditions):
        """Read agent data from the database."""
        query = (
            "SELECT * FROM rocpd_info_agent {}".format(conditions)
            if conditions
            else "SELECT * FROM rocpd_info_agent"
        )
        allowed_data = dict(
            (itr, itr)
            for itr in [
                "guid",
                "nid",
                "pid",
                "node_id",
                "absolute_index",
                "logical_index",
                "type_index",
                "gpu_index",
                "name",
                "generic_name",
                "model_name",
                "product_name",
                "vendor_name",
                "user_name",
                "logical_node_id",
            ]
        )
        return _fetch_all_objects(conn, query, factory=Agent, allowed_data=allowed_data)

    def read_nodes(conn, conditions):
        """Read node data from the database."""
        query = (
            "SELECT * FROM rocpd_info_node {}".format(conditions)
            if conditions
            else "SELECT * FROM rocpd_info_node"
        )
        allowed_data = dict(
            (itr, itr)
            for itr in [
                "id",
                "guid",
                "hash",
                "machine_id",
                "hostname",
                "system_name",
            ]
        )
        allowed_data.update({"release": "system_release", "version": "system_version"})
        return _fetch_all_objects(conn, query, factory=Node, allowed_data=allowed_data)

    def read_processes(conn, conditions):
        """Read process data from the database."""
        query = (
            "SELECT * FROM processes {}".format(conditions)
            if conditions
            else "SELECT * FROM processes"
        )
        allowed_data = dict(
            (itr, itr)
            for itr in [
                "id",
                "guid",
                "nid",
                "machine_id",
                "hostname",
                "system_name",
                "system_release",
                "system_version",
                "ppid",
                "pid",
                "init",
                "start",
                "end",
                "fini",
                "command",
            ]
        )
        return _fetch_all_objects(conn, query, factory=Process, allowed_data=allowed_data)

    def read_threads(conn, conditions):
        """Read thread data from the database."""
        query = (
            "SELECT * FROM threads {}".format(conditions)
            if conditions
            else "SELECT * FROM threads"
        )
        allowed_data = dict(
            (itr, itr)
            for itr in [
                "id",
                "guid",
                "nid",
                "machine_id",
                "hostname",
                "system_name",
                "system_release",
                "system_version",
                "ppid",
                "pid",
                "tid",
                "start",
                "end",
                "name",
            ]
        )
        return _fetch_all_objects(conn, query, factory=Thread, allowed_data=allowed_data)
