# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
# -*- coding: utf-8 -*-
#
# TARGET arch is: ['-I/usr/lib/llvm-16/lib/clang/16/include', '-DENABLE_ESMI_LIB']
# WORD_SIZE is: 8
# POINTER_SIZE is: 8
# LONGDOUBLE_SIZE is: 16
#
import ctypes


c_int128 = ctypes.c_ubyte*16
c_uint128 = c_int128
void = None
if ctypes.sizeof(ctypes.c_longdouble) == 16:
    c_long_double_t = ctypes.c_longdouble
else:
    c_long_double_t = ctypes.c_ubyte*16

class AsDictMixin:
    @classmethod
    def as_dict(cls, self):
        result = {}
        if not isinstance(self, AsDictMixin):
            # not a structure, assume it's already a python object
            return self
        if not hasattr(cls, "_fields_"):
            return result
        # sys.version_info >= (3, 5)
        # for (field, *_) in cls._fields_:  # noqa
        for field_tuple in cls._fields_:  # noqa
            field = field_tuple[0]
            if field.startswith('PADDING_'):
                continue
            value = getattr(self, field)
            type_ = type(value)
            if hasattr(value, "_length_") and hasattr(value, "_type_"):
                # array
                type_ = type_._type_
                if hasattr(type_, 'as_dict'):
                    value = [type_.as_dict(v) for v in value]
                else:
                    value = [i for i in value]
            elif hasattr(value, "contents") and hasattr(value, "_type_"):
                # pointer
                try:
                    if not hasattr(type_, "as_dict"):
                        value = value.contents
                    else:
                        type_ = type_._type_
                        value = type_.as_dict(value.contents)
                except ValueError:
                    # nullptr
                    value = None
            elif isinstance(value, AsDictMixin):
                # other structure
                value = type_.as_dict(value)
            result[field] = value
        return result


class Structure(ctypes.Structure, AsDictMixin):

    def __init__(self, *args, **kwds):
        # We don't want to use positional arguments fill PADDING_* fields

        args = dict(zip(self.__class__._field_names_(), args))
        args.update(kwds)
        super(Structure, self).__init__(**args)

    @classmethod
    def _field_names_(cls):
        if hasattr(cls, '_fields_'):
            return (f[0] for f in cls._fields_ if not f[0].startswith('PADDING'))
        else:
            return ()

    @classmethod
    def get_type(cls, field):
        for f in cls._fields_:
            if f[0] == field:
                return f[1]
        return None

    @classmethod
    def bind(cls, bound_fields):
        fields = {}
        for name, type_ in cls._fields_:
            if hasattr(type_, "restype"):
                if name in bound_fields:
                    if bound_fields[name] is None:
                        fields[name] = type_()
                    else:
                        # use a closure to capture the callback from the loop scope
                        fields[name] = (
                            type_((lambda callback: lambda *args: callback(*args))(
                                bound_fields[name]))
                        )
                    del bound_fields[name]
                else:
                    # default callback implementation (does nothing)
                    try:
                        default_ = type_(0).restype().value
                    except TypeError:
                        default_ = None
                    fields[name] = type_((
                        lambda default_: lambda *args: default_)(default_))
            else:
                # not a callback function, use default initialization
                if name in bound_fields:
                    fields[name] = bound_fields[name]
                    del bound_fields[name]
                else:
                    fields[name] = type_()
        if len(bound_fields) != 0:
            raise ValueError(
                "Cannot bind the following unknown callback(s) {}.{}".format(
                    cls.__name__, bound_fields.keys()
            ))
        return cls(**fields)


class Union(ctypes.Union, AsDictMixin):
    pass



def string_cast(char_pointer, encoding='utf-8', errors='strict'):
    value = ctypes.cast(char_pointer, ctypes.c_char_p).value
    if value is not None and encoding is not None:
        value = value.decode(encoding, errors=errors)
    return value


def char_pointer_cast(string, encoding='utf-8'):
    if encoding is not None:
        try:
            string = string.encode(encoding)
        except AttributeError:
            # In Python3, bytes has no encode attribute
            pass
    string = ctypes.c_char_p(string)
    return ctypes.cast(string, ctypes.POINTER(ctypes.c_char))



_libraries = {}
from pathlib import Path

# ---------------------------------------------------------------------------
# Dynamic library loading
# ---------------------------------------------------------------------------
# This wrapper supports four self-contained install paths:
#
#   1. pip wheel
#      The wheel ships ``libamd_smi_python.so`` next to this file.
#
#   2. system package (rpm / deb)
#      The wrapper is placed in the system Python's ``site-packages``;
#      the package also drops an ``ld.so.conf.d`` entry pointing at
#      ``/opt/rocm/lib`` so the dynamic linker resolves the SONAME
#      ``libamd_smi.so.<SOVERSION>`` without further help.
#
#   3. relocatable ROCm tree (TheRock rocm-sdk wheels, portable tarball)
#      Wrapper at ``<root>/share/amd_smi/amdsmi/``, library at
#      ``<root>/lib/<SONAME>`` -- resolved by fixed relative path.
#
#   4. the copy TheRock ships in its rocm-sdk-core wheel, also once copied
#      into site-packages: library at ``<_rocm_sdk_core>/lib/<SONAME>``.
#      TheRock marks that copy by setting ``_AMDSMI_ROCM_SDK_CORE``.
#
# A user installs ONE of these packages. We never combine paths
# from them -- no ROCM_HOME / ROCM_PATH ladders, no walking up to a
# ROCm root, no LD_LIBRARY_PATH probing. ``AMDSMI_LIB_OVERRIDE`` stays
# as a single-purpose escape hatch for ABI tests that need to load an
# alternate .so explicitly.
# ---------------------------------------------------------------------------


# SONAME the system rpm/deb ships and the relocatable tree names. Always the
# system lib, never the wheel-private libamd_smi_python.so, even when the
# wrapper is generated with -l libamd_smi_python.so. Major = src/CMakeLists.txt
# SOVERSION (= AMDSMI_LIB_VERSION_MAJOR in amdsmi.h).
_AMDSMI_LIB_SONAME = "libamd_smi.so.27"

# Whether the loader may fall back to the system SONAME after the bundled
# wheel-library check. The committed wrapper and the system rpm/deb keep this
# True. The pip wheel build flips it to False at package time so a wheel never
# loads a system libamd_smi.so -- a wheel missing its bundled
# libamd_smi_python.so fails loudly instead of silently importing an unrelated
# system library (which would risk symbol conflicts inside PyTorch / JAX).
_AMDSMI_ALLOW_SYSTEM_FALLBACK = True

# TheRock flips this to True in the copy it ships in the rocm-sdk-core wheel
# (build_tools/build_python_packages.py). That copy then loads only
# rocm-sdk-core's library, never a system libamd_smi.so found by SONAME, so a
# module from one ROCm release is not paired with another release's library.
_AMDSMI_ROCM_SDK_CORE = False


def _module_version():
    """(major, minor) of the build this module came from, read from the
    _version.py that is configured beside it, or None when it is absent."""
    import re

    try:
        text = (Path(__file__).resolve().parent / "_version.py").read_text()
    except OSError:
        return None
    m = re.search(r'__version__\s*=\s*["\'](\d+)\.(\d+)', text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _check_library_version(lib, path):
    """Reject a library newer than this module: SONAME 27 has grown structs
    between minor releases, and an older module's buffers are too small for
    them. An older library only lacks newer functions, so it is a warning."""
    expected = _module_version()
    if expected is None:
        return
    try:
        get_lib_version = lib.amdsmi_get_lib_version
    except AttributeError:
        return
    # amdsmi_version_t starts with uint32 major, minor; the buffer is larger
    # than the struct so no future layout can overflow it.
    version = (ctypes.c_uint32 * 64)()
    if get_lib_version(version) != 0:
        return
    found = (version[0], version[1])
    if found[0] != expected[0] or found[1] > expected[1]:
        raise OSError(
            "loading %s returned AMD SMI library %d.%d, which this %d.%d Python module cannot "
            "use; set AMDSMI_LIB_OVERRIDE to a library path to load it anyway"
            % ((path,) + found + expected)
        )
    if found[1] < expected[1]:
        import warnings

        warnings.warn(
            "loading %s returned AMD SMI library %d.%d, older than this %d.%d Python module; "
            "newer functions are unavailable" % ((path,) + found + expected),
            stacklevel=3,
        )


def _unload(lib):
    """Drop the reference ctypes.CDLL took on a library the version check
    rejected, so a later load by SONAME, or one PyTorch's hook redirects,
    cannot return it."""
    import _ctypes

    handle = getattr(lib, "_handle", None)
    if handle is not None and hasattr(_ctypes, "dlclose"):
        _ctypes.dlclose(handle)


def _rocm_sdk_core_dir():
    """The _rocm_sdk_core package directory, found the way an import would
    find it but without importing it, so import guards that reject third-party
    packages cannot break the load."""
    import sys

    module = sys.modules.get("_rocm_sdk_core")
    if getattr(module, "__file__", None):
        return Path(module.__file__).parent
    for entry in sys.path:
        if not isinstance(entry, str):
            continue
        candidate = Path(os.path.abspath(entry)) / "_rocm_sdk_core"
        try:
            if (candidate / "__init__.py").is_file():
                return candidate
        except OSError:
            continue
    return None


def _open_library(path, mode, errors, pinned=True):
    """Open path, reusing it when it is already loaded. PyTorch's import hook
    can redirect a plain load to another libamd_smi; with RTLD_NOLOAD the
    redirect can only return a copy the process has already loaded. A pinned
    path is then opened through ctypes.cdll, which the hook does not wrap, so
    the file asked for is the file loaded."""
    noload = getattr(os, "RTLD_NOLOAD", 0)
    for attempt in ([mode | noload] if noload else []) + [mode]:
        try:
            if attempt == mode and pinned:
                lib = ctypes.cdll.LoadLibrary(str(path))
            else:
                lib = ctypes.CDLL(str(path), mode=attempt)
        except OSError as err:
            if attempt == mode:
                errors.append(str(err))
            continue
        try:
            _check_library_version(lib, path)
        except OSError as err:
            errors.append(str(err))
            _unload(lib)
            return None
        return lib
    return None


def _load_library():
    """Load the AMD SMI shared library.

    Order:
      1. ``AMDSMI_LIB_OVERRIDE`` env var (ABI-test escape hatch).
      2. ``libamd_smi_python.so`` next to this file (pip wheel).
      3. ``<root>/lib/<SONAME>`` relative to this file (relocatable ROCm tree).
      4. In rocm-sdk-core's copy: ``_rocm_sdk_core/lib/<SONAME>``, then stop.
      5. SONAME via the dynamic linker (system rpm / deb).
      6. ``_rocm_sdk_core/lib/<SONAME>``, for a copy without TheRock's flag.
    3-6 skip a library newer than this module.
    """
    mode = getattr(ctypes, "RTLD_LOCAL", 0)

    override = os.getenv("AMDSMI_LIB_OVERRIDE")
    if override:
        return ctypes.CDLL(override, mode=mode), override

    bundled = Path(__file__).resolve().parent / "libamd_smi_python.so"
    if bundled.exists():
        return ctypes.CDLL(str(bundled), mode=mode), str(bundled)

    if not _AMDSMI_ALLOW_SYSTEM_FALLBACK:
        raise OSError(
            "bundled libamd_smi_python.so is missing from this amdsmi wheel; "
            "refusing to fall back to a system libamd_smi.so"
        )

    # Relocatable ROCm tree: <root>/lib/<SONAME>, one fixed location relative
    # to this file, tried before the bare-SONAME linker lookup (not a search).
    # amdsmi_interface.py resolves librocm-core.so the same way. A
    # present-but-unloadable file (missing deps) must not shadow the system
    # linker lookup, so fall through on OSError.
    candidates = []
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "lib" / _AMDSMI_LIB_SONAME)
    if _AMDSMI_ROCM_SDK_CORE:
        sdk_core = _rocm_sdk_core_dir()
        if sdk_core is not None:
            candidates.append(sdk_core / "lib" / _AMDSMI_LIB_SONAME)

    errors = []
    for path in candidates:
        if path.exists():
            lib = _open_library(path, mode, errors)
            if lib is not None:
                return lib, str(path)

    if _AMDSMI_ROCM_SDK_CORE:
        if sdk_core is None:
            errors.append("_rocm_sdk_core not found on sys.path")
        raise OSError(
            "no usable %s from rocm-sdk-core: %s"
            % (_AMDSMI_LIB_SONAME, "; ".join(errors) or "no file at " + ", ".join(map(str, candidates)))
        )
    lib = _open_library(_AMDSMI_LIB_SONAME, mode, errors, pinned=False)
    if lib is not None:
        return lib, _AMDSMI_LIB_SONAME

    # No system library: a module copied beside TheRock's rocm-sdk-core wheel
    # by hand, without TheRock's flag, still finds that wheel's library.
    sdk_core = _rocm_sdk_core_dir()
    if sdk_core is not None:
        path = sdk_core / "lib" / _AMDSMI_LIB_SONAME
        if path.exists():
            lib = _open_library(path, mode, errors)
            if lib is not None:
                return lib, str(path)
    raise OSError("; ".join(errors))


class _MissingLibrary:
    """Sentinel installed when the .so could not be loaded.

    Module import stays tolerant so doc / lint / multi-stage container
    builds work without a runtime ROCm install. Any *call* of a wrapped
    C symbol raises OSError with the underlying error.
    """

    __slots__ = ("_err",)

    def __init__(self, err=None):
        object.__setattr__(self, "_err", err)

    def _raise(self):
        raise OSError(
            "AMD SMI shared library could not be loaded.\n"
            f"Underlying error: {self._err}\n"
            "Hint: install amd-smi-lib (rpm/deb) or pip-install the amdsmi wheel."
        )

    def __getattr__(self, name):
        if not name.startswith("amdsmi_"):
            raise AttributeError(name)
        return _MissingLibrary(self._err)

    def __setattr__(self, name, value):
        pass

    def __call__(self, *args, **kwargs):
        self._raise()


try:
    _libraries['libamd_smi.so'], _loaded_lib_path = _load_library()
except OSError as _load_err:
    _libraries['libamd_smi.so'] = _MissingLibrary(_load_err)
    _loaded_lib_path = None


#Add support for amdsmi_free_name_value_pairs
amdsmi_free_name_value_pairs = _libraries['libamd_smi.so'].amdsmi_free_name_value_pairs
amdsmi_free_name_value_pairs.restype = None
amdsmi_free_name_value_pairs.argtypes = [ctypes.POINTER(None)]



# values for enumeration 'amdsmi_init_flags_t'
amdsmi_init_flags_t__enumvalues = {
    4294967295: 'AMDSMI_INIT_ALL_PROCESSORS',
    1: 'AMDSMI_INIT_AMD_CPUS',
    2: 'AMDSMI_INIT_AMD_GPUS',
    4: 'AMDSMI_INIT_NON_AMD_CPUS',
    8: 'AMDSMI_INIT_NON_AMD_GPUS',
    3: 'AMDSMI_INIT_AMD_APUS',
    16: 'AMDSMI_INIT_AMD_NICS',
}
AMDSMI_INIT_ALL_PROCESSORS = 4294967295
AMDSMI_INIT_AMD_CPUS = 1
AMDSMI_INIT_AMD_GPUS = 2
AMDSMI_INIT_NON_AMD_CPUS = 4
AMDSMI_INIT_NON_AMD_GPUS = 8
AMDSMI_INIT_AMD_APUS = 3
AMDSMI_INIT_AMD_NICS = 16
amdsmi_init_flags_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_mm_ip_t'
amdsmi_mm_ip_t__enumvalues = {
    0: 'AMDSMI_MM_UVD',
    1: 'AMDSMI_MM_VCE',
    2: 'AMDSMI_MM_VCN',
    3: 'AMDSMI_MM__MAX',
}
AMDSMI_MM_UVD = 0
AMDSMI_MM_VCE = 1
AMDSMI_MM_VCN = 2
AMDSMI_MM__MAX = 3
amdsmi_mm_ip_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_container_types_t'
amdsmi_container_types_t__enumvalues = {
    0: 'AMDSMI_CONTAINER_LXC',
    1: 'AMDSMI_CONTAINER_DOCKER',
}
AMDSMI_CONTAINER_LXC = 0
AMDSMI_CONTAINER_DOCKER = 1
amdsmi_container_types_t = ctypes.c_uint32 # enum
amdsmi_processor_handle = ctypes.POINTER(None)
amdsmi_socket_handle = ctypes.POINTER(None)
amdsmi_node_handle = ctypes.POINTER(None)
amdsmi_cpusocket_handle = ctypes.POINTER(None)
class struct_amdsmi_hsmp_driver_version_t(Structure):
    pass

struct_amdsmi_hsmp_driver_version_t._pack_ = 1 # source:False
struct_amdsmi_hsmp_driver_version_t._layout_ = 'ms'
struct_amdsmi_hsmp_driver_version_t._fields_ = [
    ('major', ctypes.c_uint32),
    ('minor', ctypes.c_uint32),
]

amdsmi_hsmp_driver_version_t = struct_amdsmi_hsmp_driver_version_t

# values for enumeration 'amdsmi_processor_type_t'
amdsmi_processor_type_t__enumvalues = {
    0: 'AMDSMI_PROCESSOR_TYPE_UNKNOWN',
    1: 'AMDSMI_PROCESSOR_TYPE_AMD_GPU',
    2: 'AMDSMI_PROCESSOR_TYPE_AMD_CPU',
    3: 'AMDSMI_PROCESSOR_TYPE_NON_AMD_GPU',
    4: 'AMDSMI_PROCESSOR_TYPE_NON_AMD_CPU',
    5: 'AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE',
    6: 'AMDSMI_PROCESSOR_TYPE_AMD_APU',
    7: 'AMDSMI_PROCESSOR_TYPE_AMD_NIC',
    8: 'AMDSMI_PROCESSOR_TYPE_BRCM_NIC',
    9: 'AMDSMI_PROCESSOR_TYPE_BRCM_SWITCH',
}
AMDSMI_PROCESSOR_TYPE_UNKNOWN = 0
AMDSMI_PROCESSOR_TYPE_AMD_GPU = 1
AMDSMI_PROCESSOR_TYPE_AMD_CPU = 2
AMDSMI_PROCESSOR_TYPE_NON_AMD_GPU = 3
AMDSMI_PROCESSOR_TYPE_NON_AMD_CPU = 4
AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE = 5
AMDSMI_PROCESSOR_TYPE_AMD_APU = 6
AMDSMI_PROCESSOR_TYPE_AMD_NIC = 7
AMDSMI_PROCESSOR_TYPE_BRCM_NIC = 8
AMDSMI_PROCESSOR_TYPE_BRCM_SWITCH = 9
amdsmi_processor_type_t = ctypes.c_uint32 # enum
processor_type_t = amdsmi_processor_type_t
processor_type_t__enumvalues = amdsmi_processor_type_t__enumvalues

# values for enumeration 'amdsmi_status_t'
amdsmi_status_t__enumvalues = {
    0: 'AMDSMI_STATUS_SUCCESS',
    1: 'AMDSMI_STATUS_INVAL',
    2: 'AMDSMI_STATUS_NOT_SUPPORTED',
    3: 'AMDSMI_STATUS_NOT_YET_IMPLEMENTED',
    4: 'AMDSMI_STATUS_FAIL_LOAD_MODULE',
    5: 'AMDSMI_STATUS_FAIL_LOAD_SYMBOL',
    6: 'AMDSMI_STATUS_DRM_ERROR',
    7: 'AMDSMI_STATUS_API_FAILED',
    8: 'AMDSMI_STATUS_TIMEOUT',
    9: 'AMDSMI_STATUS_RETRY',
    10: 'AMDSMI_STATUS_NO_PERM',
    11: 'AMDSMI_STATUS_INTERRUPT',
    12: 'AMDSMI_STATUS_IO',
    13: 'AMDSMI_STATUS_ADDRESS_FAULT',
    14: 'AMDSMI_STATUS_FILE_ERROR',
    15: 'AMDSMI_STATUS_OUT_OF_RESOURCES',
    16: 'AMDSMI_STATUS_INTERNAL_EXCEPTION',
    17: 'AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS',
    18: 'AMDSMI_STATUS_INIT_ERROR',
    19: 'AMDSMI_STATUS_REFCOUNT_OVERFLOW',
    20: 'AMDSMI_STATUS_DIRECTORY_NOT_FOUND',
    21: 'AMDSMI_STATUS_IPC_ERROR',
    30: 'AMDSMI_STATUS_BUSY',
    31: 'AMDSMI_STATUS_NOT_FOUND',
    32: 'AMDSMI_STATUS_NOT_INIT',
    33: 'AMDSMI_STATUS_NO_SLOT',
    34: 'AMDSMI_STATUS_DRIVER_NOT_LOADED',
    39: 'AMDSMI_STATUS_MORE_DATA',
    40: 'AMDSMI_STATUS_NO_DATA',
    41: 'AMDSMI_STATUS_INSUFFICIENT_SIZE',
    42: 'AMDSMI_STATUS_UNEXPECTED_SIZE',
    43: 'AMDSMI_STATUS_UNEXPECTED_DATA',
    44: 'AMDSMI_STATUS_NON_AMD_CPU',
    45: 'AMDSMI_STATUS_NO_ENERGY_DRV',
    46: 'AMDSMI_STATUS_NO_MSR_DRV',
    47: 'AMDSMI_STATUS_NO_HSMP_DRV',
    48: 'AMDSMI_STATUS_NO_HSMP_SUP',
    49: 'AMDSMI_STATUS_NO_HSMP_MSG_SUP',
    50: 'AMDSMI_STATUS_HSMP_TIMEOUT',
    51: 'AMDSMI_STATUS_NO_DRV',
    52: 'AMDSMI_STATUS_FILE_NOT_FOUND',
    53: 'AMDSMI_STATUS_ARG_PTR_NULL',
    54: 'AMDSMI_STATUS_AMDGPU_RESTART_ERR',
    55: 'AMDSMI_STATUS_SETTING_UNAVAILABLE',
    56: 'AMDSMI_STATUS_CORRUPTED_EEPROM',
    4294967294: 'AMDSMI_STATUS_MAP_ERROR',
    4294967295: 'AMDSMI_STATUS_UNKNOWN_ERROR',
}
AMDSMI_STATUS_SUCCESS = 0
AMDSMI_STATUS_INVAL = 1
AMDSMI_STATUS_NOT_SUPPORTED = 2
AMDSMI_STATUS_NOT_YET_IMPLEMENTED = 3
AMDSMI_STATUS_FAIL_LOAD_MODULE = 4
AMDSMI_STATUS_FAIL_LOAD_SYMBOL = 5
AMDSMI_STATUS_DRM_ERROR = 6
AMDSMI_STATUS_API_FAILED = 7
AMDSMI_STATUS_TIMEOUT = 8
AMDSMI_STATUS_RETRY = 9
AMDSMI_STATUS_NO_PERM = 10
AMDSMI_STATUS_INTERRUPT = 11
AMDSMI_STATUS_IO = 12
AMDSMI_STATUS_ADDRESS_FAULT = 13
AMDSMI_STATUS_FILE_ERROR = 14
AMDSMI_STATUS_OUT_OF_RESOURCES = 15
AMDSMI_STATUS_INTERNAL_EXCEPTION = 16
AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS = 17
AMDSMI_STATUS_INIT_ERROR = 18
AMDSMI_STATUS_REFCOUNT_OVERFLOW = 19
AMDSMI_STATUS_DIRECTORY_NOT_FOUND = 20
AMDSMI_STATUS_IPC_ERROR = 21
AMDSMI_STATUS_BUSY = 30
AMDSMI_STATUS_NOT_FOUND = 31
AMDSMI_STATUS_NOT_INIT = 32
AMDSMI_STATUS_NO_SLOT = 33
AMDSMI_STATUS_DRIVER_NOT_LOADED = 34
AMDSMI_STATUS_MORE_DATA = 39
AMDSMI_STATUS_NO_DATA = 40
AMDSMI_STATUS_INSUFFICIENT_SIZE = 41
AMDSMI_STATUS_UNEXPECTED_SIZE = 42
AMDSMI_STATUS_UNEXPECTED_DATA = 43
AMDSMI_STATUS_NON_AMD_CPU = 44
AMDSMI_STATUS_NO_ENERGY_DRV = 45
AMDSMI_STATUS_NO_MSR_DRV = 46
AMDSMI_STATUS_NO_HSMP_DRV = 47
AMDSMI_STATUS_NO_HSMP_SUP = 48
AMDSMI_STATUS_NO_HSMP_MSG_SUP = 49
AMDSMI_STATUS_HSMP_TIMEOUT = 50
AMDSMI_STATUS_NO_DRV = 51
AMDSMI_STATUS_FILE_NOT_FOUND = 52
AMDSMI_STATUS_ARG_PTR_NULL = 53
AMDSMI_STATUS_AMDGPU_RESTART_ERR = 54
AMDSMI_STATUS_SETTING_UNAVAILABLE = 55
AMDSMI_STATUS_CORRUPTED_EEPROM = 56
AMDSMI_STATUS_MAP_ERROR = 4294967294
AMDSMI_STATUS_UNKNOWN_ERROR = 4294967295
amdsmi_status_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_clk_type_t'
amdsmi_clk_type_t__enumvalues = {
    0: 'AMDSMI_CLK_TYPE_SYS',
    0: 'AMDSMI_CLK_TYPE_FIRST',
    0: 'AMDSMI_CLK_TYPE_GFX',
    1: 'AMDSMI_CLK_TYPE_DF',
    2: 'AMDSMI_CLK_TYPE_DCEF',
    3: 'AMDSMI_CLK_TYPE_SOC',
    4: 'AMDSMI_CLK_TYPE_MEM',
    5: 'AMDSMI_CLK_TYPE_PCIE',
    6: 'AMDSMI_CLK_TYPE_VCLK0',
    7: 'AMDSMI_CLK_TYPE_VCLK1',
    8: 'AMDSMI_CLK_TYPE_DCLK0',
    9: 'AMDSMI_CLK_TYPE_DCLK1',
    9: 'AMDSMI_CLK_TYPE__MAX',
}
AMDSMI_CLK_TYPE_SYS = 0
AMDSMI_CLK_TYPE_FIRST = 0
AMDSMI_CLK_TYPE_GFX = 0
AMDSMI_CLK_TYPE_DF = 1
AMDSMI_CLK_TYPE_DCEF = 2
AMDSMI_CLK_TYPE_SOC = 3
AMDSMI_CLK_TYPE_MEM = 4
AMDSMI_CLK_TYPE_PCIE = 5
AMDSMI_CLK_TYPE_VCLK0 = 6
AMDSMI_CLK_TYPE_VCLK1 = 7
AMDSMI_CLK_TYPE_DCLK0 = 8
AMDSMI_CLK_TYPE_DCLK1 = 9
AMDSMI_CLK_TYPE__MAX = 9
amdsmi_clk_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_accelerator_partition_type_t'
amdsmi_accelerator_partition_type_t__enumvalues = {
    0: 'AMDSMI_ACCELERATOR_PARTITION_INVALID',
    1: 'AMDSMI_ACCELERATOR_PARTITION_SPX',
    2: 'AMDSMI_ACCELERATOR_PARTITION_DPX',
    3: 'AMDSMI_ACCELERATOR_PARTITION_TPX',
    4: 'AMDSMI_ACCELERATOR_PARTITION_QPX',
    5: 'AMDSMI_ACCELERATOR_PARTITION_CPX',
    6: 'AMDSMI_ACCELERATOR_PARTITION_MAX',
}
AMDSMI_ACCELERATOR_PARTITION_INVALID = 0
AMDSMI_ACCELERATOR_PARTITION_SPX = 1
AMDSMI_ACCELERATOR_PARTITION_DPX = 2
AMDSMI_ACCELERATOR_PARTITION_TPX = 3
AMDSMI_ACCELERATOR_PARTITION_QPX = 4
AMDSMI_ACCELERATOR_PARTITION_CPX = 5
AMDSMI_ACCELERATOR_PARTITION_MAX = 6
amdsmi_accelerator_partition_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_accelerator_partition_resource_type_t'
amdsmi_accelerator_partition_resource_type_t__enumvalues = {
    0: 'AMDSMI_ACCELERATOR_XCC',
    1: 'AMDSMI_ACCELERATOR_ENCODER',
    2: 'AMDSMI_ACCELERATOR_DECODER',
    3: 'AMDSMI_ACCELERATOR_DMA',
    4: 'AMDSMI_ACCELERATOR_JPEG',
    5: 'AMDSMI_ACCELERATOR_MAX',
}
AMDSMI_ACCELERATOR_XCC = 0
AMDSMI_ACCELERATOR_ENCODER = 1
AMDSMI_ACCELERATOR_DECODER = 2
AMDSMI_ACCELERATOR_DMA = 3
AMDSMI_ACCELERATOR_JPEG = 4
AMDSMI_ACCELERATOR_MAX = 5
amdsmi_accelerator_partition_resource_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_compute_partition_type_t'
amdsmi_compute_partition_type_t__enumvalues = {
    0: 'AMDSMI_COMPUTE_PARTITION_INVALID',
    1: 'AMDSMI_COMPUTE_PARTITION_SPX',
    2: 'AMDSMI_COMPUTE_PARTITION_DPX',
    3: 'AMDSMI_COMPUTE_PARTITION_TPX',
    4: 'AMDSMI_COMPUTE_PARTITION_QPX',
    5: 'AMDSMI_COMPUTE_PARTITION_CPX',
}
AMDSMI_COMPUTE_PARTITION_INVALID = 0
AMDSMI_COMPUTE_PARTITION_SPX = 1
AMDSMI_COMPUTE_PARTITION_DPX = 2
AMDSMI_COMPUTE_PARTITION_TPX = 3
AMDSMI_COMPUTE_PARTITION_QPX = 4
AMDSMI_COMPUTE_PARTITION_CPX = 5
amdsmi_compute_partition_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_compute_partition_mem_alloc_mode_t'
amdsmi_compute_partition_mem_alloc_mode_t__enumvalues = {
    0: 'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_INVALID',
    1: 'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_CAPPING',
    2: 'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_ALL',
}
AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_INVALID = 0
AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_CAPPING = 1
AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_ALL = 2
amdsmi_compute_partition_mem_alloc_mode_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_accelerator_partition_mem_alloc_mode_t'
amdsmi_accelerator_partition_mem_alloc_mode_t__enumvalues = {
    0: 'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_INVALID',
    1: 'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_CAPPING',
    2: 'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_ALL',
}
AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_INVALID = 0
AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_CAPPING = 1
AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_ALL = 2
amdsmi_accelerator_partition_mem_alloc_mode_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_memory_partition_type_t'
amdsmi_memory_partition_type_t__enumvalues = {
    0: 'AMDSMI_MEMORY_PARTITION_UNKNOWN',
    1: 'AMDSMI_MEMORY_PARTITION_NPS1',
    2: 'AMDSMI_MEMORY_PARTITION_NPS2',
    4: 'AMDSMI_MEMORY_PARTITION_NPS4',
    8: 'AMDSMI_MEMORY_PARTITION_NPS8',
}
AMDSMI_MEMORY_PARTITION_UNKNOWN = 0
AMDSMI_MEMORY_PARTITION_NPS1 = 1
AMDSMI_MEMORY_PARTITION_NPS2 = 2
AMDSMI_MEMORY_PARTITION_NPS4 = 4
AMDSMI_MEMORY_PARTITION_NPS8 = 8
amdsmi_memory_partition_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_temperature_type_t'
amdsmi_temperature_type_t__enumvalues = {
    0: 'AMDSMI_TEMPERATURE_TYPE_EDGE',
    0: 'AMDSMI_TEMPERATURE_TYPE_FIRST',
    1: 'AMDSMI_TEMPERATURE_TYPE_HOTSPOT',
    1: 'AMDSMI_TEMPERATURE_TYPE_JUNCTION',
    2: 'AMDSMI_TEMPERATURE_TYPE_VRAM',
    3: 'AMDSMI_TEMPERATURE_TYPE_HBM_0',
    4: 'AMDSMI_TEMPERATURE_TYPE_HBM_1',
    5: 'AMDSMI_TEMPERATURE_TYPE_HBM_2',
    6: 'AMDSMI_TEMPERATURE_TYPE_HBM_3',
    7: 'AMDSMI_TEMPERATURE_TYPE_PLX',
    100: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST',
    100: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X',
    101: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC',
    102: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC_2',
    103: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_VDD18_VR',
    104: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_B_VR',
    105: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_D_VR',
    106: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_1',
    107: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_2',
    108: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_3',
    109: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_POL',
    110: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_B_POL',
    111: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_D_POL',
    112: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_54V_FUSE',
    113: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_0',
    114: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_1',
    115: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_2',
    116: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_3',
    117: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_4',
    118: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_5',
    119: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_6',
    120: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_7',
    121: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_8',
    122: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_9',
    123: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_0',
    124: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_1',
    125: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_2',
    126: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_3',
    127: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FPGA',
    149: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_LAST',
    150: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_FIRST',
    150: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD0',
    151: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD1',
    152: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD2',
    153: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD3',
    154: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_A',
    155: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_C',
    156: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_A',
    157: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_C',
    158: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_085_HBM',
    159: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_B',
    160: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_D',
    161: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_USR',
    162: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_E32',
    163: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_B',
    164: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_D',
    165: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_B',
    166: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_D',
    167: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_A',
    168: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_C',
    169: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_A',
    170: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_C',
    171: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_UCIE',
    172: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAA',
    173: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_A',
    174: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_C',
    175: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075',
    176: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X0',
    177: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X1',
    178: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_B',
    179: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_D',
    180: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_B',
    181: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_D',
    199: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_LAST',
    181: 'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_LAST',
    200: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_FIRST',
    200: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA',
    201: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FRONT',
    202: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_BACK',
    203: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM7',
    204: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_IBC',
    205: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_UFPGA',
    206: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM1',
    207: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_HSC',
    208: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_2_3_HSC',
    209: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_HSC',
    210: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_6_7_HSC',
    211: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_0V72_VR',
    212: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_3V3_VR',
    213: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_2_3_1V2_VR',
    214: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_6_7_1V2_VR',
    215: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_0V9_VR',
    216: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR',
    217: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_2_3_0V9_VR',
    218: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_6_7_0V9_VR',
    219: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_2_3_3V3_VR',
    220: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_6_7_3V3_VR',
    221: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC_HSC',
    222: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC',
    223: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX',
    224: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1',
    225: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_2',
    226: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_3',
    227: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_4',
    249: 'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_LAST',
    249: 'AMDSMI_TEMPERATURE_TYPE__MAX',
}
AMDSMI_TEMPERATURE_TYPE_EDGE = 0
AMDSMI_TEMPERATURE_TYPE_FIRST = 0
AMDSMI_TEMPERATURE_TYPE_HOTSPOT = 1
AMDSMI_TEMPERATURE_TYPE_JUNCTION = 1
AMDSMI_TEMPERATURE_TYPE_VRAM = 2
AMDSMI_TEMPERATURE_TYPE_HBM_0 = 3
AMDSMI_TEMPERATURE_TYPE_HBM_1 = 4
AMDSMI_TEMPERATURE_TYPE_HBM_2 = 5
AMDSMI_TEMPERATURE_TYPE_HBM_3 = 6
AMDSMI_TEMPERATURE_TYPE_PLX = 7
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST = 100
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X = 100
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC = 101
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC_2 = 102
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_VDD18_VR = 103
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_B_VR = 104
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_D_VR = 105
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_1 = 106
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_2 = 107
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_3 = 108
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_POL = 109
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_B_POL = 110
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_D_POL = 111
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_54V_FUSE = 112
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_0 = 113
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_1 = 114
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_2 = 115
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_3 = 116
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_4 = 117
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_5 = 118
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_6 = 119
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_7 = 120
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_8 = 121
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_9 = 122
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_0 = 123
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_1 = 124
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_2 = 125
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_3 = 126
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FPGA = 127
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_LAST = 149
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_FIRST = 150
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD0 = 150
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD1 = 151
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD2 = 152
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD3 = 153
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_A = 154
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_C = 155
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_A = 156
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_C = 157
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_085_HBM = 158
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_B = 159
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_D = 160
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_USR = 161
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_E32 = 162
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_B = 163
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_D = 164
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_B = 165
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_D = 166
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_A = 167
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_C = 168
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_A = 169
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_C = 170
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_UCIE = 171
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAA = 172
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_A = 173
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_C = 174
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075 = 175
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X0 = 176
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X1 = 177
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_B = 178
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_D = 179
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_B = 180
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_D = 181
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_LAST = 199
AMDSMI_TEMPERATURE_TYPE_GPUBOARD_LAST = 181
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_FIRST = 200
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA = 200
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FRONT = 201
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_BACK = 202
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM7 = 203
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_IBC = 204
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_UFPGA = 205
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM1 = 206
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_HSC = 207
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_2_3_HSC = 208
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_HSC = 209
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_6_7_HSC = 210
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_0V72_VR = 211
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_3V3_VR = 212
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_2_3_1V2_VR = 213
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_6_7_1V2_VR = 214
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_0V9_VR = 215
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR = 216
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_2_3_0V9_VR = 217
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_6_7_0V9_VR = 218
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_2_3_3V3_VR = 219
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_6_7_3V3_VR = 220
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC_HSC = 221
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC = 222
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX = 223
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1 = 224
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_2 = 225
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_3 = 226
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_4 = 227
AMDSMI_TEMPERATURE_TYPE_BASEBOARD_LAST = 249
AMDSMI_TEMPERATURE_TYPE__MAX = 249
amdsmi_temperature_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_fw_block_t'
amdsmi_fw_block_t__enumvalues = {
    1: 'AMDSMI_FW_ID_SMU',
    1: 'AMDSMI_FW_ID_FIRST',
    2: 'AMDSMI_FW_ID_CP_CE',
    3: 'AMDSMI_FW_ID_CP_PFP',
    4: 'AMDSMI_FW_ID_CP_ME',
    5: 'AMDSMI_FW_ID_CP_MEC_JT1',
    6: 'AMDSMI_FW_ID_CP_MEC_JT2',
    7: 'AMDSMI_FW_ID_CP_MEC1',
    8: 'AMDSMI_FW_ID_CP_MEC2',
    9: 'AMDSMI_FW_ID_RLC',
    10: 'AMDSMI_FW_ID_SDMA0',
    11: 'AMDSMI_FW_ID_SDMA1',
    12: 'AMDSMI_FW_ID_SDMA2',
    13: 'AMDSMI_FW_ID_SDMA3',
    14: 'AMDSMI_FW_ID_SDMA4',
    15: 'AMDSMI_FW_ID_SDMA5',
    16: 'AMDSMI_FW_ID_SDMA6',
    17: 'AMDSMI_FW_ID_SDMA7',
    18: 'AMDSMI_FW_ID_VCN',
    19: 'AMDSMI_FW_ID_UVD',
    20: 'AMDSMI_FW_ID_VCE',
    21: 'AMDSMI_FW_ID_ISP',
    22: 'AMDSMI_FW_ID_DMCU_ERAM',
    23: 'AMDSMI_FW_ID_DMCU_ISR',
    24: 'AMDSMI_FW_ID_RLC_RESTORE_LIST_GPM_MEM',
    25: 'AMDSMI_FW_ID_RLC_RESTORE_LIST_SRM_MEM',
    26: 'AMDSMI_FW_ID_RLC_RESTORE_LIST_CNTL',
    27: 'AMDSMI_FW_ID_RLC_V',
    28: 'AMDSMI_FW_ID_MMSCH',
    29: 'AMDSMI_FW_ID_PSP_SYSDRV',
    30: 'AMDSMI_FW_ID_PSP_SOSDRV',
    31: 'AMDSMI_FW_ID_PSP_TOC',
    32: 'AMDSMI_FW_ID_PSP_KEYDB',
    33: 'AMDSMI_FW_ID_DFC',
    34: 'AMDSMI_FW_ID_PSP_SPL',
    35: 'AMDSMI_FW_ID_DRV_CAP',
    36: 'AMDSMI_FW_ID_MC',
    37: 'AMDSMI_FW_ID_PSP_BL',
    38: 'AMDSMI_FW_ID_CP_PM4',
    39: 'AMDSMI_FW_ID_RLC_P',
    40: 'AMDSMI_FW_ID_SEC_POLICY_STAGE2',
    41: 'AMDSMI_FW_ID_REG_ACCESS_WHITELIST',
    42: 'AMDSMI_FW_ID_IMU_DRAM',
    43: 'AMDSMI_FW_ID_IMU_IRAM',
    44: 'AMDSMI_FW_ID_SDMA_TH0',
    45: 'AMDSMI_FW_ID_SDMA_TH1',
    46: 'AMDSMI_FW_ID_CP_MES',
    47: 'AMDSMI_FW_ID_MES_KIQ',
    48: 'AMDSMI_FW_ID_MES_STACK',
    49: 'AMDSMI_FW_ID_MES_THREAD1',
    50: 'AMDSMI_FW_ID_MES_THREAD1_STACK',
    51: 'AMDSMI_FW_ID_RLX6',
    52: 'AMDSMI_FW_ID_RLX6_DRAM_BOOT',
    53: 'AMDSMI_FW_ID_RS64_ME',
    54: 'AMDSMI_FW_ID_RS64_ME_P0_DATA',
    55: 'AMDSMI_FW_ID_RS64_ME_P1_DATA',
    56: 'AMDSMI_FW_ID_RS64_PFP',
    57: 'AMDSMI_FW_ID_RS64_PFP_P0_DATA',
    58: 'AMDSMI_FW_ID_RS64_PFP_P1_DATA',
    59: 'AMDSMI_FW_ID_RS64_MEC',
    60: 'AMDSMI_FW_ID_RS64_MEC_P0_DATA',
    61: 'AMDSMI_FW_ID_RS64_MEC_P1_DATA',
    62: 'AMDSMI_FW_ID_RS64_MEC_P2_DATA',
    63: 'AMDSMI_FW_ID_RS64_MEC_P3_DATA',
    64: 'AMDSMI_FW_ID_PPTABLE',
    65: 'AMDSMI_FW_ID_PSP_SOC',
    66: 'AMDSMI_FW_ID_PSP_DBG',
    67: 'AMDSMI_FW_ID_PSP_INTF',
    68: 'AMDSMI_FW_ID_RLX6_CORE1',
    69: 'AMDSMI_FW_ID_RLX6_DRAM_BOOT_CORE1',
    70: 'AMDSMI_FW_ID_RLCV_LX7',
    71: 'AMDSMI_FW_ID_RLC_SAVE_RESTORE_LIST',
    72: 'AMDSMI_FW_ID_ASD',
    73: 'AMDSMI_FW_ID_TA_RAS',
    74: 'AMDSMI_FW_ID_TA_XGMI',
    75: 'AMDSMI_FW_ID_RLC_SRLG',
    76: 'AMDSMI_FW_ID_RLC_SRLS',
    77: 'AMDSMI_FW_ID_PM',
    78: 'AMDSMI_FW_ID_DMCU',
    79: 'AMDSMI_FW_ID_PLDM_BUNDLE',
    80: 'AMDSMI_FW_ID__MAX',
}
AMDSMI_FW_ID_SMU = 1
AMDSMI_FW_ID_FIRST = 1
AMDSMI_FW_ID_CP_CE = 2
AMDSMI_FW_ID_CP_PFP = 3
AMDSMI_FW_ID_CP_ME = 4
AMDSMI_FW_ID_CP_MEC_JT1 = 5
AMDSMI_FW_ID_CP_MEC_JT2 = 6
AMDSMI_FW_ID_CP_MEC1 = 7
AMDSMI_FW_ID_CP_MEC2 = 8
AMDSMI_FW_ID_RLC = 9
AMDSMI_FW_ID_SDMA0 = 10
AMDSMI_FW_ID_SDMA1 = 11
AMDSMI_FW_ID_SDMA2 = 12
AMDSMI_FW_ID_SDMA3 = 13
AMDSMI_FW_ID_SDMA4 = 14
AMDSMI_FW_ID_SDMA5 = 15
AMDSMI_FW_ID_SDMA6 = 16
AMDSMI_FW_ID_SDMA7 = 17
AMDSMI_FW_ID_VCN = 18
AMDSMI_FW_ID_UVD = 19
AMDSMI_FW_ID_VCE = 20
AMDSMI_FW_ID_ISP = 21
AMDSMI_FW_ID_DMCU_ERAM = 22
AMDSMI_FW_ID_DMCU_ISR = 23
AMDSMI_FW_ID_RLC_RESTORE_LIST_GPM_MEM = 24
AMDSMI_FW_ID_RLC_RESTORE_LIST_SRM_MEM = 25
AMDSMI_FW_ID_RLC_RESTORE_LIST_CNTL = 26
AMDSMI_FW_ID_RLC_V = 27
AMDSMI_FW_ID_MMSCH = 28
AMDSMI_FW_ID_PSP_SYSDRV = 29
AMDSMI_FW_ID_PSP_SOSDRV = 30
AMDSMI_FW_ID_PSP_TOC = 31
AMDSMI_FW_ID_PSP_KEYDB = 32
AMDSMI_FW_ID_DFC = 33
AMDSMI_FW_ID_PSP_SPL = 34
AMDSMI_FW_ID_DRV_CAP = 35
AMDSMI_FW_ID_MC = 36
AMDSMI_FW_ID_PSP_BL = 37
AMDSMI_FW_ID_CP_PM4 = 38
AMDSMI_FW_ID_RLC_P = 39
AMDSMI_FW_ID_SEC_POLICY_STAGE2 = 40
AMDSMI_FW_ID_REG_ACCESS_WHITELIST = 41
AMDSMI_FW_ID_IMU_DRAM = 42
AMDSMI_FW_ID_IMU_IRAM = 43
AMDSMI_FW_ID_SDMA_TH0 = 44
AMDSMI_FW_ID_SDMA_TH1 = 45
AMDSMI_FW_ID_CP_MES = 46
AMDSMI_FW_ID_MES_KIQ = 47
AMDSMI_FW_ID_MES_STACK = 48
AMDSMI_FW_ID_MES_THREAD1 = 49
AMDSMI_FW_ID_MES_THREAD1_STACK = 50
AMDSMI_FW_ID_RLX6 = 51
AMDSMI_FW_ID_RLX6_DRAM_BOOT = 52
AMDSMI_FW_ID_RS64_ME = 53
AMDSMI_FW_ID_RS64_ME_P0_DATA = 54
AMDSMI_FW_ID_RS64_ME_P1_DATA = 55
AMDSMI_FW_ID_RS64_PFP = 56
AMDSMI_FW_ID_RS64_PFP_P0_DATA = 57
AMDSMI_FW_ID_RS64_PFP_P1_DATA = 58
AMDSMI_FW_ID_RS64_MEC = 59
AMDSMI_FW_ID_RS64_MEC_P0_DATA = 60
AMDSMI_FW_ID_RS64_MEC_P1_DATA = 61
AMDSMI_FW_ID_RS64_MEC_P2_DATA = 62
AMDSMI_FW_ID_RS64_MEC_P3_DATA = 63
AMDSMI_FW_ID_PPTABLE = 64
AMDSMI_FW_ID_PSP_SOC = 65
AMDSMI_FW_ID_PSP_DBG = 66
AMDSMI_FW_ID_PSP_INTF = 67
AMDSMI_FW_ID_RLX6_CORE1 = 68
AMDSMI_FW_ID_RLX6_DRAM_BOOT_CORE1 = 69
AMDSMI_FW_ID_RLCV_LX7 = 70
AMDSMI_FW_ID_RLC_SAVE_RESTORE_LIST = 71
AMDSMI_FW_ID_ASD = 72
AMDSMI_FW_ID_TA_RAS = 73
AMDSMI_FW_ID_TA_XGMI = 74
AMDSMI_FW_ID_RLC_SRLG = 75
AMDSMI_FW_ID_RLC_SRLS = 76
AMDSMI_FW_ID_PM = 77
AMDSMI_FW_ID_DMCU = 78
AMDSMI_FW_ID_PLDM_BUNDLE = 79
AMDSMI_FW_ID__MAX = 80
amdsmi_fw_block_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_vram_type_t'
amdsmi_vram_type_t__enumvalues = {
    0: 'AMDSMI_VRAM_TYPE_UNKNOWN',
    1: 'AMDSMI_VRAM_TYPE_HBM',
    2: 'AMDSMI_VRAM_TYPE_HBM2',
    3: 'AMDSMI_VRAM_TYPE_HBM2E',
    4: 'AMDSMI_VRAM_TYPE_HBM3',
    5: 'AMDSMI_VRAM_TYPE_HBM3E',
    6: 'AMDSMI_VRAM_TYPE_HBM4',
    10: 'AMDSMI_VRAM_TYPE_DDR2',
    11: 'AMDSMI_VRAM_TYPE_DDR3',
    12: 'AMDSMI_VRAM_TYPE_DDR4',
    13: 'AMDSMI_VRAM_TYPE_DDR5',
    17: 'AMDSMI_VRAM_TYPE_GDDR1',
    18: 'AMDSMI_VRAM_TYPE_GDDR2',
    19: 'AMDSMI_VRAM_TYPE_GDDR3',
    20: 'AMDSMI_VRAM_TYPE_GDDR4',
    21: 'AMDSMI_VRAM_TYPE_GDDR5',
    22: 'AMDSMI_VRAM_TYPE_GDDR6',
    23: 'AMDSMI_VRAM_TYPE_GDDR7',
    30: 'AMDSMI_VRAM_TYPE_LPDDR4',
    31: 'AMDSMI_VRAM_TYPE_LPDDR5',
    31: 'AMDSMI_VRAM_TYPE__MAX',
}
AMDSMI_VRAM_TYPE_UNKNOWN = 0
AMDSMI_VRAM_TYPE_HBM = 1
AMDSMI_VRAM_TYPE_HBM2 = 2
AMDSMI_VRAM_TYPE_HBM2E = 3
AMDSMI_VRAM_TYPE_HBM3 = 4
AMDSMI_VRAM_TYPE_HBM3E = 5
AMDSMI_VRAM_TYPE_HBM4 = 6
AMDSMI_VRAM_TYPE_DDR2 = 10
AMDSMI_VRAM_TYPE_DDR3 = 11
AMDSMI_VRAM_TYPE_DDR4 = 12
AMDSMI_VRAM_TYPE_DDR5 = 13
AMDSMI_VRAM_TYPE_GDDR1 = 17
AMDSMI_VRAM_TYPE_GDDR2 = 18
AMDSMI_VRAM_TYPE_GDDR3 = 19
AMDSMI_VRAM_TYPE_GDDR4 = 20
AMDSMI_VRAM_TYPE_GDDR5 = 21
AMDSMI_VRAM_TYPE_GDDR6 = 22
AMDSMI_VRAM_TYPE_GDDR7 = 23
AMDSMI_VRAM_TYPE_LPDDR4 = 30
AMDSMI_VRAM_TYPE_LPDDR5 = 31
AMDSMI_VRAM_TYPE__MAX = 31
amdsmi_vram_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_range_t(Structure):
    pass

struct_amdsmi_range_t._pack_ = 1 # source:False
struct_amdsmi_range_t._layout_ = 'ms'
struct_amdsmi_range_t._fields_ = [
    ('lower_bound', ctypes.c_uint64),
    ('upper_bound', ctypes.c_uint64),
    ('reserved', ctypes.c_uint64 * 2),
]

amdsmi_range_t = struct_amdsmi_range_t
class struct_amdsmi_xgmi_info_t(Structure):
    pass

struct_amdsmi_xgmi_info_t._pack_ = 1 # source:False
struct_amdsmi_xgmi_info_t._layout_ = 'ms'
struct_amdsmi_xgmi_info_t._fields_ = [
    ('xgmi_lanes', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 7),
    ('xgmi_hive_id', ctypes.c_uint64),
    ('xgmi_node_id', ctypes.c_uint64),
    ('index', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 9),
]

amdsmi_xgmi_info_t = struct_amdsmi_xgmi_info_t
class struct_amdsmi_vram_usage_t(Structure):
    pass

struct_amdsmi_vram_usage_t._pack_ = 1 # source:False
struct_amdsmi_vram_usage_t._layout_ = 'ms'
struct_amdsmi_vram_usage_t._fields_ = [
    ('vram_total', ctypes.c_uint32),
    ('vram_used', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 2),
]

amdsmi_vram_usage_t = struct_amdsmi_vram_usage_t
class struct_amdsmi_violation_status_t(Structure):
    pass

struct_amdsmi_violation_status_t._pack_ = 1 # source:False
struct_amdsmi_violation_status_t._layout_ = 'ms'
struct_amdsmi_violation_status_t._fields_ = [
    ('reference_timestamp', ctypes.c_uint64),
    ('violation_timestamp', ctypes.c_uint64),
    ('acc_counter', ctypes.c_uint64),
    ('acc_prochot_thrm', ctypes.c_uint64),
    ('acc_ppt_pwr', ctypes.c_uint64),
    ('acc_socket_thrm', ctypes.c_uint64),
    ('acc_vr_thrm', ctypes.c_uint64),
    ('acc_hbm_thrm', ctypes.c_uint64),
    ('acc_gfx_clk_below_host_limit', ctypes.c_uint64),
    ('per_prochot_thrm', ctypes.c_uint64),
    ('per_ppt_pwr', ctypes.c_uint64),
    ('per_socket_thrm', ctypes.c_uint64),
    ('per_vr_thrm', ctypes.c_uint64),
    ('per_hbm_thrm', ctypes.c_uint64),
    ('per_gfx_clk_below_host_limit', ctypes.c_uint64),
    ('active_prochot_thrm', ctypes.c_ubyte),
    ('active_ppt_pwr', ctypes.c_ubyte),
    ('active_socket_thrm', ctypes.c_ubyte),
    ('active_vr_thrm', ctypes.c_ubyte),
    ('active_hbm_thrm', ctypes.c_ubyte),
    ('active_gfx_clk_below_host_limit', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('acc_gfx_clk_below_host_limit_pwr', ctypes.c_uint64 * 8 * 8),
    ('acc_gfx_clk_below_host_limit_thm', ctypes.c_uint64 * 8 * 8),
    ('acc_low_utilization', ctypes.c_uint64 * 8 * 8),
    ('acc_gfx_clk_below_host_limit_total', ctypes.c_uint64 * 8 * 8),
    ('per_gfx_clk_below_host_limit_pwr', ctypes.c_uint64 * 8 * 8),
    ('per_gfx_clk_below_host_limit_thm', ctypes.c_uint64 * 8 * 8),
    ('per_low_utilization', ctypes.c_uint64 * 8 * 8),
    ('per_gfx_clk_below_host_limit_total', ctypes.c_uint64 * 8 * 8),
    ('active_gfx_clk_below_host_limit_pwr', ctypes.c_ubyte * 8 * 8),
    ('active_gfx_clk_below_host_limit_thm', ctypes.c_ubyte * 8 * 8),
    ('active_low_utilization', ctypes.c_ubyte * 8 * 8),
    ('active_gfx_clk_below_host_limit_total', ctypes.c_ubyte * 8 * 8),
    ('reserved', ctypes.c_uint64 * 8 * 8),
    ('reserved2', ctypes.c_uint64 * 8 * 8),
    ('reserved3', ctypes.c_uint64 * 8 * 8),
]

amdsmi_violation_status_t = struct_amdsmi_violation_status_t
class struct_amdsmi_frequency_range_t(Structure):
    pass

struct_amdsmi_frequency_range_t._pack_ = 1 # source:False
struct_amdsmi_frequency_range_t._layout_ = 'ms'
struct_amdsmi_frequency_range_t._fields_ = [
    ('supported_freq_range', amdsmi_range_t),
    ('current_freq_range', amdsmi_range_t),
    ('reserved', ctypes.c_uint32 * 8),
]

amdsmi_frequency_range_t = struct_amdsmi_frequency_range_t
class union_amdsmi_bdf_t(Union):
    pass

class struct_bdf_(Structure):
    pass

struct_bdf_._pack_ = 1 # source:False
struct_bdf_._layout_ = 'ms'
struct_bdf_._fields_ = [
    ('function_number', ctypes.c_uint64, 3),
    ('device_number', ctypes.c_uint64, 5),
    ('bus_number', ctypes.c_uint64, 8),
    ('domain_number', ctypes.c_uint64, 48),
]

class struct_amdsmi_bdf_t_1(Structure):
    pass

struct_amdsmi_bdf_t_1._pack_ = 1 # source:False
struct_amdsmi_bdf_t_1._layout_ = 'ms'
struct_amdsmi_bdf_t_1._fields_ = [
    ('function_number', ctypes.c_uint64, 3),
    ('device_number', ctypes.c_uint64, 5),
    ('bus_number', ctypes.c_uint64, 8),
    ('domain_number', ctypes.c_uint64, 48),
]

union_amdsmi_bdf_t._pack_ = 1 # source:False
union_amdsmi_bdf_t._layout_ = 'ms'

union_amdsmi_bdf_t._fields_ = [
    ('bdf', struct_bdf_),
    ('_0', struct_amdsmi_bdf_t_1),
    ('as_uint', ctypes.c_uint64),
]

amdsmi_bdf_t = union_amdsmi_bdf_t
class struct_amdsmi_enumeration_info_t(Structure):
    pass

struct_amdsmi_enumeration_info_t._pack_ = 1 # source:False
struct_amdsmi_enumeration_info_t._layout_ = 'ms'
struct_amdsmi_enumeration_info_t._fields_ = [
    ('drm_render', ctypes.c_uint32),
    ('drm_card', ctypes.c_uint32),
    ('hsa_id', ctypes.c_uint32),
    ('hip_id', ctypes.c_uint32),
    ('hip_uuid', ctypes.c_char * 256),
    ('oam_id', ctypes.c_uint32),
    ('physical_acc_id', ctypes.c_uint32),
]

amdsmi_enumeration_info_t = struct_amdsmi_enumeration_info_t

# values for enumeration 'amdsmi_card_form_factor_t'
amdsmi_card_form_factor_t__enumvalues = {
    0: 'AMDSMI_CARD_FORM_FACTOR_PCIE',
    1: 'AMDSMI_CARD_FORM_FACTOR_OAM',
    2: 'AMDSMI_CARD_FORM_FACTOR_CEM',
    3: 'AMDSMI_CARD_FORM_FACTOR_UNKNOWN',
    4: 'AMDSMI_CARD_FORM_FACTOR_EAM',
}
AMDSMI_CARD_FORM_FACTOR_PCIE = 0
AMDSMI_CARD_FORM_FACTOR_OAM = 1
AMDSMI_CARD_FORM_FACTOR_CEM = 2
AMDSMI_CARD_FORM_FACTOR_UNKNOWN = 3
AMDSMI_CARD_FORM_FACTOR_EAM = 4
amdsmi_card_form_factor_t = ctypes.c_uint32 # enum
class struct_amdsmi_pcie_info_t(Structure):
    pass

class struct_pcie_static_(Structure):
    pass

struct_pcie_static_._pack_ = 1 # source:False
struct_pcie_static_._layout_ = 'ms'
struct_pcie_static_._fields_ = [
    ('max_pcie_width', ctypes.c_uint16),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('max_pcie_speed', ctypes.c_uint32),
    ('pcie_interface_version', ctypes.c_uint32),
    ('slot_type', amdsmi_card_form_factor_t),
    ('max_pcie_interface_version', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 9),
]

class struct_pcie_metric_(Structure):
    pass

struct_pcie_metric_._pack_ = 1 # source:False
struct_pcie_metric_._layout_ = 'ms'
struct_pcie_metric_._fields_ = [
    ('pcie_width', ctypes.c_uint16),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('pcie_speed', ctypes.c_uint32),
    ('pcie_bandwidth', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('pcie_replay_count', ctypes.c_uint64),
    ('pcie_l0_to_recovery_count', ctypes.c_uint64),
    ('pcie_replay_roll_over_count', ctypes.c_uint64),
    ('pcie_nak_sent_count', ctypes.c_uint64),
    ('pcie_nak_received_count', ctypes.c_uint64),
    ('pcie_lc_perf_other_end_recovery_count', ctypes.c_uint32),
    ('PADDING_2', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 12),
]

struct_amdsmi_pcie_info_t._pack_ = 1 # source:False
struct_amdsmi_pcie_info_t._layout_ = 'ms'
struct_amdsmi_pcie_info_t._fields_ = [
    ('pcie_static', struct_pcie_static_),
    ('pcie_metric', struct_pcie_metric_),
    ('reserved', ctypes.c_uint64 * 32),
]

amdsmi_pcie_info_t = struct_amdsmi_pcie_info_t
class struct_amdsmi_power_cap_info_t(Structure):
    pass

struct_amdsmi_power_cap_info_t._pack_ = 1 # source:False
struct_amdsmi_power_cap_info_t._layout_ = 'ms'
struct_amdsmi_power_cap_info_t._fields_ = [
    ('power_cap', ctypes.c_uint64),
    ('default_power_cap', ctypes.c_uint64),
    ('dpm_cap', ctypes.c_uint64),
    ('min_power_cap', ctypes.c_uint64),
    ('max_power_cap', ctypes.c_uint64),
    ('reserved', ctypes.c_uint64 * 3),
]

amdsmi_power_cap_info_t = struct_amdsmi_power_cap_info_t

# values for enumeration 'amdsmi_power_cap_type_t'
amdsmi_power_cap_type_t__enumvalues = {
    0: 'AMDSMI_POWER_CAP_TYPE_PPT0',
    1: 'AMDSMI_POWER_CAP_TYPE_PPT1',
}
AMDSMI_POWER_CAP_TYPE_PPT0 = 0
AMDSMI_POWER_CAP_TYPE_PPT1 = 1
amdsmi_power_cap_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_vbios_info_t(Structure):
    pass

struct_amdsmi_vbios_info_t._pack_ = 1 # source:False
struct_amdsmi_vbios_info_t._layout_ = 'ms'
struct_amdsmi_vbios_info_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('build_date', ctypes.c_char * 256),
    ('part_number', ctypes.c_char * 256),
    ('version', ctypes.c_char * 256),
    ('boot_firmware', ctypes.c_char * 256),
    ('reserved', ctypes.c_uint64 * 36),
]

amdsmi_vbios_info_t = struct_amdsmi_vbios_info_t

# values for enumeration 'amdsmi_cache_property_type_t'
amdsmi_cache_property_type_t__enumvalues = {
    1: 'AMDSMI_CACHE_PROPERTY_ENABLED',
    2: 'AMDSMI_CACHE_PROPERTY_DATA_CACHE',
    4: 'AMDSMI_CACHE_PROPERTY_INST_CACHE',
    8: 'AMDSMI_CACHE_PROPERTY_CPU_CACHE',
    16: 'AMDSMI_CACHE_PROPERTY_SIMD_CACHE',
}
AMDSMI_CACHE_PROPERTY_ENABLED = 1
AMDSMI_CACHE_PROPERTY_DATA_CACHE = 2
AMDSMI_CACHE_PROPERTY_INST_CACHE = 4
AMDSMI_CACHE_PROPERTY_CPU_CACHE = 8
AMDSMI_CACHE_PROPERTY_SIMD_CACHE = 16
amdsmi_cache_property_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_gpu_cache_info_t(Structure):
    pass

class struct_cache_(Structure):
    pass

struct_cache_._pack_ = 1 # source:False
struct_cache_._layout_ = 'ms'
struct_cache_._fields_ = [
    ('cache_properties', ctypes.c_uint32),
    ('cache_size', ctypes.c_uint32),
    ('cache_level', ctypes.c_uint32),
    ('max_num_cu_shared', ctypes.c_uint32),
    ('num_cache_instance', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 3),
]

struct_amdsmi_gpu_cache_info_t._pack_ = 1 # source:False
struct_amdsmi_gpu_cache_info_t._layout_ = 'ms'
struct_amdsmi_gpu_cache_info_t._fields_ = [
    ('num_cache_types', ctypes.c_uint32),
    ('cache', struct_cache_ * 10),
    ('reserved', ctypes.c_uint32 * 15),
]

amdsmi_gpu_cache_info_t = struct_amdsmi_gpu_cache_info_t
class struct_amdsmi_fw_info_t(Structure):
    pass

class struct_fw_info_list_(Structure):
    pass

struct_fw_info_list_._pack_ = 1 # source:False
struct_fw_info_list_._layout_ = 'ms'
struct_fw_info_list_._fields_ = [
    ('fw_id', amdsmi_fw_block_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('fw_version', ctypes.c_uint64),
    ('reserved', ctypes.c_uint64 * 2),
]

struct_amdsmi_fw_info_t._pack_ = 1 # source:False
struct_amdsmi_fw_info_t._layout_ = 'ms'
struct_amdsmi_fw_info_t._fields_ = [
    ('num_fw_info', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 7),
    ('fw_info_list', struct_fw_info_list_ * 80),
    ('reserved', ctypes.c_uint32 * 7),
    ('PADDING_1', ctypes.c_ubyte * 4),
]

amdsmi_fw_info_t = struct_amdsmi_fw_info_t
class struct_amdsmi_asic_info_t(Structure):
    pass

struct_amdsmi_asic_info_t._pack_ = 1 # source:False
struct_amdsmi_asic_info_t._layout_ = 'ms'
struct_amdsmi_asic_info_t._fields_ = [
    ('market_name', ctypes.c_char * 256),
    ('vendor_id', ctypes.c_uint32),
    ('vendor_name', ctypes.c_char * 256),
    ('subvendor_id', ctypes.c_uint32),
    ('device_id', ctypes.c_uint64),
    ('rev_id', ctypes.c_uint32),
    ('asic_serial', ctypes.c_char * 256),
    ('oam_id', ctypes.c_uint32),
    ('num_of_compute_units', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('target_graphics_version', ctypes.c_uint64),
    ('subsystem_id', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('flags', ctypes.c_uint64),
    ('physical_acc_id', ctypes.c_uint32),
    ('chip_rev_id', ctypes.c_uint32),
    ('external_rev_id', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 15),
]

amdsmi_asic_info_t = struct_amdsmi_asic_info_t
class struct_amdsmi_kfd_info_t(Structure):
    pass

struct_amdsmi_kfd_info_t._pack_ = 1 # source:False
struct_amdsmi_kfd_info_t._layout_ = 'ms'
struct_amdsmi_kfd_info_t._fields_ = [
    ('kfd_id', ctypes.c_uint64),
    ('node_id', ctypes.c_uint32),
    ('current_partition_id', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 12),
]

amdsmi_kfd_info_t = struct_amdsmi_kfd_info_t
class union_amdsmi_nps_caps_t(Union):
    pass

class struct_nps_flags_(Structure):
    pass

struct_nps_flags_._pack_ = 1 # source:False
struct_nps_flags_._layout_ = 'ms'
struct_nps_flags_._fields_ = [
    ('nps1_cap', ctypes.c_uint32, 1),
    ('nps2_cap', ctypes.c_uint32, 1),
    ('nps4_cap', ctypes.c_uint32, 1),
    ('nps8_cap', ctypes.c_uint32, 1),
    ('reserved', ctypes.c_uint32, 28),
]

union_amdsmi_nps_caps_t._pack_ = 1 # source:False
union_amdsmi_nps_caps_t._layout_ = 'ms'
union_amdsmi_nps_caps_t._fields_ = [
    ('nps_flags', struct_nps_flags_),
    ('nps_cap_mask', ctypes.c_uint32),
]

amdsmi_nps_caps_t = union_amdsmi_nps_caps_t
class struct_amdsmi_memory_partition_config_t(Structure):
    pass

class struct_numa_range_(Structure):
    pass

struct_numa_range_._pack_ = 1 # source:False
struct_numa_range_._layout_ = 'ms'
struct_numa_range_._fields_ = [
    ('memory_type', amdsmi_vram_type_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('start', ctypes.c_uint64),
    ('end', ctypes.c_uint64),
]

struct_amdsmi_memory_partition_config_t._pack_ = 1 # source:False
struct_amdsmi_memory_partition_config_t._layout_ = 'ms'
struct_amdsmi_memory_partition_config_t._fields_ = [
    ('partition_caps', amdsmi_nps_caps_t),
    ('mp_mode', amdsmi_memory_partition_type_t),
    ('num_numa_ranges', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('numa_range', struct_numa_range_ * 32),
    ('reserved', ctypes.c_uint64 * 11),
]

amdsmi_memory_partition_config_t = struct_amdsmi_memory_partition_config_t
class struct_amdsmi_accelerator_partition_profile_t(Structure):
    pass

struct_amdsmi_accelerator_partition_profile_t._pack_ = 1 # source:False
struct_amdsmi_accelerator_partition_profile_t._layout_ = 'ms'
struct_amdsmi_accelerator_partition_profile_t._fields_ = [
    ('profile_type', amdsmi_accelerator_partition_type_t),
    ('num_partitions', ctypes.c_uint32),
    ('memory_caps', amdsmi_nps_caps_t),
    ('profile_index', ctypes.c_uint32),
    ('num_resources', ctypes.c_uint32),
    ('resources', ctypes.c_uint32 * 32 * 8),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 13),
]

amdsmi_accelerator_partition_profile_t = struct_amdsmi_accelerator_partition_profile_t
class struct_amdsmi_accelerator_partition_resource_profile_t(Structure):
    pass

struct_amdsmi_accelerator_partition_resource_profile_t._pack_ = 1 # source:False
struct_amdsmi_accelerator_partition_resource_profile_t._layout_ = 'ms'
struct_amdsmi_accelerator_partition_resource_profile_t._fields_ = [
    ('profile_index', ctypes.c_uint32),
    ('resource_type', amdsmi_accelerator_partition_resource_type_t),
    ('partition_resource', ctypes.c_uint32),
    ('num_partitions_share_resource', ctypes.c_uint32),
    ('reserved', ctypes.c_uint64 * 6),
]

amdsmi_accelerator_partition_resource_profile_t = struct_amdsmi_accelerator_partition_resource_profile_t
class struct_amdsmi_accelerator_partition_profile_config_t(Structure):
    pass

struct_amdsmi_accelerator_partition_profile_config_t._pack_ = 1 # source:False
struct_amdsmi_accelerator_partition_profile_config_t._layout_ = 'ms'
struct_amdsmi_accelerator_partition_profile_config_t._fields_ = [
    ('num_profiles', ctypes.c_uint32),
    ('num_resource_profiles', ctypes.c_uint32),
    ('resource_profiles', struct_amdsmi_accelerator_partition_resource_profile_t * 32),
    ('default_profile_index', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('profiles', struct_amdsmi_accelerator_partition_profile_t * 32),
    ('reserved', ctypes.c_uint64 * 30),
]

amdsmi_accelerator_partition_profile_config_t = struct_amdsmi_accelerator_partition_profile_config_t

# values for enumeration 'amdsmi_link_type_t'
amdsmi_link_type_t__enumvalues = {
    0: 'AMDSMI_LINK_TYPE_INTERNAL',
    1: 'AMDSMI_LINK_TYPE_PCIE',
    2: 'AMDSMI_LINK_TYPE_XGMI',
    3: 'AMDSMI_LINK_TYPE_NOT_APPLICABLE',
    4: 'AMDSMI_LINK_TYPE_UNKNOWN',
    5: 'AMDSMI_LINK_TYPE_NUMA',
    6: 'AMDSMI_LINK_TYPE_XNUMA',
}
AMDSMI_LINK_TYPE_INTERNAL = 0
AMDSMI_LINK_TYPE_PCIE = 1
AMDSMI_LINK_TYPE_XGMI = 2
AMDSMI_LINK_TYPE_NOT_APPLICABLE = 3
AMDSMI_LINK_TYPE_UNKNOWN = 4
AMDSMI_LINK_TYPE_NUMA = 5
AMDSMI_LINK_TYPE_XNUMA = 6
amdsmi_link_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_cpu_util_t(Structure):
    pass

struct_amdsmi_cpu_util_t._pack_ = 1 # source:False
struct_amdsmi_cpu_util_t._layout_ = 'ms'
struct_amdsmi_cpu_util_t._fields_ = [
    ('cpu_util_total', ctypes.c_uint32),
    ('cpu_util_user', ctypes.c_uint32),
    ('cpu_util_nice', ctypes.c_uint32),
    ('cpu_util_sys', ctypes.c_uint32),
    ('cpu_util_irq', ctypes.c_uint32),
]

amdsmi_cpu_util_t = struct_amdsmi_cpu_util_t

# values for enumeration 'amdsmi_link_status_t'
amdsmi_link_status_t__enumvalues = {
    0: 'AMDSMI_LINK_STATUS_ENABLED',
    1: 'AMDSMI_LINK_STATUS_DISABLED',
    2: 'AMDSMI_LINK_STATUS_INACTIVE',
    3: 'AMDSMI_LINK_STATUS_ERROR',
}
AMDSMI_LINK_STATUS_ENABLED = 0
AMDSMI_LINK_STATUS_DISABLED = 1
AMDSMI_LINK_STATUS_INACTIVE = 2
AMDSMI_LINK_STATUS_ERROR = 3
amdsmi_link_status_t = ctypes.c_uint32 # enum
class struct_amdsmi_link_topology_t(Structure):
    pass

struct_amdsmi_link_topology_t._pack_ = 1 # source:False
struct_amdsmi_link_topology_t._layout_ = 'ms'
struct_amdsmi_link_topology_t._fields_ = [
    ('weight', ctypes.c_uint64),
    ('link_status', amdsmi_link_status_t),
    ('link_type', amdsmi_link_type_t),
    ('num_hops', ctypes.c_ubyte),
    ('fb_sharing', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('reserved', ctypes.c_uint32 * 10),
    ('PADDING_1', ctypes.c_ubyte * 4),
]

amdsmi_link_topology_t = struct_amdsmi_link_topology_t
class struct_amdsmi_link_metrics_t(Structure):
    pass

class struct__links(Structure):
    pass

struct__links._pack_ = 1 # source:False
struct__links._layout_ = 'ms'
struct__links._fields_ = [
    ('bdf', amdsmi_bdf_t),
    ('bit_rate', ctypes.c_uint32),
    ('max_bandwidth', ctypes.c_uint32),
    ('link_type', amdsmi_link_type_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('read', ctypes.c_uint64),
    ('write', ctypes.c_uint64),
    ('link_status', amdsmi_link_status_t),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 1),
]

struct_amdsmi_link_metrics_t._pack_ = 1 # source:False
struct_amdsmi_link_metrics_t._layout_ = 'ms'
struct_amdsmi_link_metrics_t._fields_ = [
    ('num_links', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('links', struct__links * 64),
    ('reserved', ctypes.c_uint64 * 7),
]

amdsmi_link_metrics_t = struct_amdsmi_link_metrics_t
class struct_amdsmi_cpu_link_t(Structure):
    pass

struct_amdsmi_cpu_link_t._pack_ = 1 # source:False
struct_amdsmi_cpu_link_t._layout_ = 'ms'
struct_amdsmi_cpu_link_t._fields_ = [
    ('package_id', ctypes.c_uint32),
    ('link_type', amdsmi_link_type_t),
    ('reserved', ctypes.c_uint64 * 4),
]

amdsmi_cpu_link_t = struct_amdsmi_cpu_link_t
class struct_amdsmi_vram_info_t(Structure):
    pass

struct_amdsmi_vram_info_t._pack_ = 1 # source:False
struct_amdsmi_vram_info_t._layout_ = 'ms'
struct_amdsmi_vram_info_t._fields_ = [
    ('vram_type', amdsmi_vram_type_t),
    ('vram_vendor', ctypes.c_char * 256),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('vram_size', ctypes.c_uint64),
    ('vram_bit_width', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('vram_max_bandwidth', ctypes.c_uint64),
    ('reserved', ctypes.c_uint64 * 37),
]

amdsmi_vram_info_t = struct_amdsmi_vram_info_t
class struct_amdsmi_driver_info_t(Structure):
    pass

struct_amdsmi_driver_info_t._pack_ = 1 # source:False
struct_amdsmi_driver_info_t._layout_ = 'ms'
struct_amdsmi_driver_info_t._fields_ = [
    ('driver_version', ctypes.c_char * 256),
    ('driver_date', ctypes.c_char * 256),
    ('driver_name', ctypes.c_char * 256),
]

amdsmi_driver_info_t = struct_amdsmi_driver_info_t

# values for enumeration 'amdsmi_driver_package_t'
amdsmi_driver_package_t__enumvalues = {
    0: 'AMDSMI_DRIVER_PACKAGE_NONE',
    1: 'AMDSMI_DRIVER_PACKAGE_DKMS',
    2: 'AMDSMI_DRIVER_PACKAGE_KMOD',
}
AMDSMI_DRIVER_PACKAGE_NONE = 0
AMDSMI_DRIVER_PACKAGE_DKMS = 1
AMDSMI_DRIVER_PACKAGE_KMOD = 2
amdsmi_driver_package_t = ctypes.c_uint32 # enum
class struct_amdsmi_driver_info_v2_t(Structure):
    pass

struct_amdsmi_driver_info_v2_t._pack_ = 1 # source:False
struct_amdsmi_driver_info_v2_t._layout_ = 'ms'
struct_amdsmi_driver_info_v2_t._fields_ = [
    ('driver_version', ctypes.c_char * 256),
    ('driver_date', ctypes.c_char * 256),
    ('driver_name', ctypes.c_char * 256),
    ('driver_kernel_version', ctypes.c_char * 256),
    ('amdgpu_driver_version', ctypes.c_char * 256),
    ('driver_build_version', ctypes.c_char * 256),
    ('driver_full_version', ctypes.c_char * 256),
    ('driver_package', amdsmi_driver_package_t),
    ('reserved', ctypes.c_uint32 * 575),
]

amdsmi_driver_info_v2_t = struct_amdsmi_driver_info_v2_t
class struct_amdsmi_board_info_t(Structure):
    pass

struct_amdsmi_board_info_t._pack_ = 1 # source:False
struct_amdsmi_board_info_t._layout_ = 'ms'
struct_amdsmi_board_info_t._fields_ = [
    ('model_number', ctypes.c_char * 256),
    ('product_serial', ctypes.c_char * 256),
    ('fru_id', ctypes.c_char * 256),
    ('product_name', ctypes.c_char * 256),
    ('manufacturer_name', ctypes.c_char * 256),
    ('reserved', ctypes.c_uint64 * 64),
]

amdsmi_board_info_t = struct_amdsmi_board_info_t
class struct_amdsmi_power_info_t(Structure):
    pass

struct_amdsmi_power_info_t._pack_ = 1 # source:False
struct_amdsmi_power_info_t._layout_ = 'ms'
struct_amdsmi_power_info_t._fields_ = [
    ('socket_power', ctypes.c_uint64),
    ('current_socket_power', ctypes.c_uint32),
    ('average_socket_power', ctypes.c_uint32),
    ('gfx_voltage', ctypes.c_uint64),
    ('soc_voltage', ctypes.c_uint64),
    ('mem_voltage', ctypes.c_uint64),
    ('power_limit', ctypes.c_uint32),
    ('ubb_power', ctypes.c_uint32),
    ('reserved', ctypes.c_uint64 * 18),
]

amdsmi_power_info_t = struct_amdsmi_power_info_t
class struct_amdsmi_clk_info_t(Structure):
    pass

struct_amdsmi_clk_info_t._pack_ = 1 # source:False
struct_amdsmi_clk_info_t._layout_ = 'ms'
struct_amdsmi_clk_info_t._fields_ = [
    ('clk', ctypes.c_uint32),
    ('min_clk', ctypes.c_uint32),
    ('max_clk', ctypes.c_uint32),
    ('clk_locked', ctypes.c_ubyte),
    ('clk_deep_sleep', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('reserved', ctypes.c_uint32 * 4),
]

amdsmi_clk_info_t = struct_amdsmi_clk_info_t
class struct_amdsmi_engine_usage_t(Structure):
    pass

struct_amdsmi_engine_usage_t._pack_ = 1 # source:False
struct_amdsmi_engine_usage_t._layout_ = 'ms'
struct_amdsmi_engine_usage_t._fields_ = [
    ('gfx_activity', ctypes.c_uint32),
    ('umc_activity', ctypes.c_uint32),
    ('mm_activity', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 13),
]

amdsmi_engine_usage_t = struct_amdsmi_engine_usage_t
amdsmi_process_handle_t = ctypes.c_uint32
class struct_amdsmi_proc_info_t(Structure):
    pass

class struct_engine_usage_(Structure):
    pass

struct_engine_usage_._pack_ = 1 # source:False
struct_engine_usage_._layout_ = 'ms'
struct_engine_usage_._fields_ = [
    ('gfx', ctypes.c_uint64),
    ('enc', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 12),
]

class struct_memory_usage_(Structure):
    pass

struct_memory_usage_._pack_ = 1 # source:False
struct_memory_usage_._layout_ = 'ms'
struct_memory_usage_._fields_ = [
    ('gtt_mem', ctypes.c_uint64),
    ('cpu_mem', ctypes.c_uint64),
    ('vram_mem', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 10),
]

struct_amdsmi_proc_info_t._pack_ = 1 # source:False
struct_amdsmi_proc_info_t._layout_ = 'ms'
struct_amdsmi_proc_info_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('pid', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('mem', ctypes.c_uint64),
    ('engine_usage', struct_engine_usage_),
    ('memory_usage', struct_memory_usage_),
    ('container_name', ctypes.c_char * 256),
    ('cu_occupancy', ctypes.c_uint32),
    ('evicted_time', ctypes.c_uint32),
    ('sdma_usage', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 8),
]

amdsmi_proc_info_t = struct_amdsmi_proc_info_t
class struct_amdsmi_proc_gpu_entry_t(Structure):
    pass

class struct_amdsmi_proc_gpu_entry_t_engine_usage(Structure):
    pass

struct_amdsmi_proc_gpu_entry_t_engine_usage._pack_ = 1 # source:False
struct_amdsmi_proc_gpu_entry_t_engine_usage._layout_ = 'ms'
struct_amdsmi_proc_gpu_entry_t_engine_usage._fields_ = [
    ('gfx', ctypes.c_uint64),
    ('enc', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 12),
]

class struct_amdsmi_proc_gpu_entry_t_memory_usage(Structure):
    pass

struct_amdsmi_proc_gpu_entry_t_memory_usage._pack_ = 1 # source:False
struct_amdsmi_proc_gpu_entry_t_memory_usage._layout_ = 'ms'
struct_amdsmi_proc_gpu_entry_t_memory_usage._fields_ = [
    ('gtt_mem', ctypes.c_uint64),
    ('cpu_mem', ctypes.c_uint64),
    ('vram_mem', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 10),
]

struct_amdsmi_proc_gpu_entry_t._pack_ = 1 # source:False
struct_amdsmi_proc_gpu_entry_t._layout_ = 'ms'
struct_amdsmi_proc_gpu_entry_t._fields_ = [
    ('gpu_index', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('mem', ctypes.c_uint64),
    ('engine_usage', struct_amdsmi_proc_gpu_entry_t_engine_usage),
    ('memory_usage', struct_amdsmi_proc_gpu_entry_t_memory_usage),
    ('cu_occupancy', ctypes.c_uint32),
    ('evicted_time', ctypes.c_uint32),
    ('sdma_usage', ctypes.c_uint64),
    ('reserved', ctypes.c_uint32 * 8),
]

amdsmi_proc_gpu_entry_t = struct_amdsmi_proc_gpu_entry_t
class struct_amdsmi_proc_info_by_pid_t(Structure):
    pass

struct_amdsmi_proc_info_by_pid_t._pack_ = 1 # source:False
struct_amdsmi_proc_info_by_pid_t._layout_ = 'ms'
struct_amdsmi_proc_info_by_pid_t._fields_ = [
    ('pid', ctypes.c_uint32),
    ('name', ctypes.c_char * 256),
    ('container_name', ctypes.c_char * 256),
    ('num_gpus', ctypes.c_uint32),
    ('gpus', struct_amdsmi_proc_gpu_entry_t * 32),
]

amdsmi_proc_info_by_pid_t = struct_amdsmi_proc_info_by_pid_t
class struct_amdsmi_p2p_capability_t(Structure):
    pass

struct_amdsmi_p2p_capability_t._pack_ = 1 # source:False
struct_amdsmi_p2p_capability_t._layout_ = 'ms'
struct_amdsmi_p2p_capability_t._fields_ = [
    ('is_iolink_coherent', ctypes.c_ubyte),
    ('is_iolink_atomics_32bit', ctypes.c_ubyte),
    ('is_iolink_atomics_64bit', ctypes.c_ubyte),
    ('is_iolink_dma', ctypes.c_ubyte),
    ('is_iolink_bi_directional', ctypes.c_ubyte),
]

amdsmi_p2p_capability_t = struct_amdsmi_p2p_capability_t

# values for enumeration 'amdsmi_dev_perf_level_t'
amdsmi_dev_perf_level_t__enumvalues = {
    0: 'AMDSMI_DEV_PERF_LEVEL_AUTO',
    0: 'AMDSMI_DEV_PERF_LEVEL_FIRST',
    1: 'AMDSMI_DEV_PERF_LEVEL_LOW',
    2: 'AMDSMI_DEV_PERF_LEVEL_HIGH',
    3: 'AMDSMI_DEV_PERF_LEVEL_MANUAL',
    4: 'AMDSMI_DEV_PERF_LEVEL_STABLE_STD',
    5: 'AMDSMI_DEV_PERF_LEVEL_STABLE_PEAK',
    6: 'AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_MCLK',
    7: 'AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_SCLK',
    8: 'AMDSMI_DEV_PERF_LEVEL_DETERMINISM',
    8: 'AMDSMI_DEV_PERF_LEVEL_LAST',
    256: 'AMDSMI_DEV_PERF_LEVEL_UNKNOWN',
}
AMDSMI_DEV_PERF_LEVEL_AUTO = 0
AMDSMI_DEV_PERF_LEVEL_FIRST = 0
AMDSMI_DEV_PERF_LEVEL_LOW = 1
AMDSMI_DEV_PERF_LEVEL_HIGH = 2
AMDSMI_DEV_PERF_LEVEL_MANUAL = 3
AMDSMI_DEV_PERF_LEVEL_STABLE_STD = 4
AMDSMI_DEV_PERF_LEVEL_STABLE_PEAK = 5
AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_MCLK = 6
AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_SCLK = 7
AMDSMI_DEV_PERF_LEVEL_DETERMINISM = 8
AMDSMI_DEV_PERF_LEVEL_LAST = 8
AMDSMI_DEV_PERF_LEVEL_UNKNOWN = 256
amdsmi_dev_perf_level_t = ctypes.c_uint32 # enum
amdsmi_event_handle_t = ctypes.c_uint64

# values for enumeration 'amdsmi_event_group_t'
amdsmi_event_group_t__enumvalues = {
    0: 'AMDSMI_EVNT_GRP_XGMI',
    10: 'AMDSMI_EVNT_GRP_XGMI_DATA_OUT',
    4294967295: 'AMDSMI_EVNT_GRP_INVALID',
}
AMDSMI_EVNT_GRP_XGMI = 0
AMDSMI_EVNT_GRP_XGMI_DATA_OUT = 10
AMDSMI_EVNT_GRP_INVALID = 4294967295
amdsmi_event_group_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_event_type_t'
amdsmi_event_type_t__enumvalues = {
    0: 'AMDSMI_EVNT_FIRST',
    0: 'AMDSMI_EVNT_XGMI_FIRST',
    0: 'AMDSMI_EVNT_XGMI_0_NOP_TX',
    1: 'AMDSMI_EVNT_XGMI_0_REQUEST_TX',
    2: 'AMDSMI_EVNT_XGMI_0_RESPONSE_TX',
    3: 'AMDSMI_EVNT_XGMI_0_BEATS_TX',
    4: 'AMDSMI_EVNT_XGMI_1_NOP_TX',
    5: 'AMDSMI_EVNT_XGMI_1_REQUEST_TX',
    6: 'AMDSMI_EVNT_XGMI_1_RESPONSE_TX',
    7: 'AMDSMI_EVNT_XGMI_1_BEATS_TX',
    7: 'AMDSMI_EVNT_XGMI_LAST',
    10: 'AMDSMI_EVNT_XGMI_DATA_OUT_FIRST',
    10: 'AMDSMI_EVNT_XGMI_DATA_OUT_0',
    11: 'AMDSMI_EVNT_XGMI_DATA_OUT_1',
    12: 'AMDSMI_EVNT_XGMI_DATA_OUT_2',
    13: 'AMDSMI_EVNT_XGMI_DATA_OUT_3',
    14: 'AMDSMI_EVNT_XGMI_DATA_OUT_4',
    15: 'AMDSMI_EVNT_XGMI_DATA_OUT_5',
    15: 'AMDSMI_EVNT_XGMI_DATA_OUT_LAST',
    15: 'AMDSMI_EVNT_LAST',
}
AMDSMI_EVNT_FIRST = 0
AMDSMI_EVNT_XGMI_FIRST = 0
AMDSMI_EVNT_XGMI_0_NOP_TX = 0
AMDSMI_EVNT_XGMI_0_REQUEST_TX = 1
AMDSMI_EVNT_XGMI_0_RESPONSE_TX = 2
AMDSMI_EVNT_XGMI_0_BEATS_TX = 3
AMDSMI_EVNT_XGMI_1_NOP_TX = 4
AMDSMI_EVNT_XGMI_1_REQUEST_TX = 5
AMDSMI_EVNT_XGMI_1_RESPONSE_TX = 6
AMDSMI_EVNT_XGMI_1_BEATS_TX = 7
AMDSMI_EVNT_XGMI_LAST = 7
AMDSMI_EVNT_XGMI_DATA_OUT_FIRST = 10
AMDSMI_EVNT_XGMI_DATA_OUT_0 = 10
AMDSMI_EVNT_XGMI_DATA_OUT_1 = 11
AMDSMI_EVNT_XGMI_DATA_OUT_2 = 12
AMDSMI_EVNT_XGMI_DATA_OUT_3 = 13
AMDSMI_EVNT_XGMI_DATA_OUT_4 = 14
AMDSMI_EVNT_XGMI_DATA_OUT_5 = 15
AMDSMI_EVNT_XGMI_DATA_OUT_LAST = 15
AMDSMI_EVNT_LAST = 15
amdsmi_event_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_counter_command_t'
amdsmi_counter_command_t__enumvalues = {
    0: 'AMDSMI_CNTR_CMD_START',
    1: 'AMDSMI_CNTR_CMD_STOP',
}
AMDSMI_CNTR_CMD_START = 0
AMDSMI_CNTR_CMD_STOP = 1
amdsmi_counter_command_t = ctypes.c_uint32 # enum
class struct_amdsmi_counter_value_t(Structure):
    pass

struct_amdsmi_counter_value_t._pack_ = 1 # source:False
struct_amdsmi_counter_value_t._layout_ = 'ms'
struct_amdsmi_counter_value_t._fields_ = [
    ('value', ctypes.c_uint64),
    ('time_enabled', ctypes.c_uint64),
    ('time_running', ctypes.c_uint64),
]

amdsmi_counter_value_t = struct_amdsmi_counter_value_t

# values for enumeration 'amdsmi_evt_notification_type_t'
amdsmi_evt_notification_type_t__enumvalues = {
    0: 'AMDSMI_EVT_NOTIF_NONE',
    1: 'AMDSMI_EVT_NOTIF_VMFAULT',
    1: 'AMDSMI_EVT_NOTIF_FIRST',
    2: 'AMDSMI_EVT_NOTIF_THERMAL_THROTTLE',
    3: 'AMDSMI_EVT_NOTIF_GPU_PRE_RESET',
    4: 'AMDSMI_EVT_NOTIF_GPU_POST_RESET',
    5: 'AMDSMI_EVT_NOTIF_MIGRATE_START',
    6: 'AMDSMI_EVT_NOTIF_MIGRATE_END',
    7: 'AMDSMI_EVT_NOTIF_PAGE_FAULT_START',
    8: 'AMDSMI_EVT_NOTIF_PAGE_FAULT_END',
    9: 'AMDSMI_EVT_NOTIF_QUEUE_EVICTION',
    10: 'AMDSMI_EVT_NOTIF_QUEUE_RESTORE',
    11: 'AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU',
    12: 'AMDSMI_EVT_NOTIF_PROCESS_START',
    13: 'AMDSMI_EVT_NOTIF_PROCESS_END',
    13: 'AMDSMI_EVT_NOTIF_LAST',
}
AMDSMI_EVT_NOTIF_NONE = 0
AMDSMI_EVT_NOTIF_VMFAULT = 1
AMDSMI_EVT_NOTIF_FIRST = 1
AMDSMI_EVT_NOTIF_THERMAL_THROTTLE = 2
AMDSMI_EVT_NOTIF_GPU_PRE_RESET = 3
AMDSMI_EVT_NOTIF_GPU_POST_RESET = 4
AMDSMI_EVT_NOTIF_MIGRATE_START = 5
AMDSMI_EVT_NOTIF_MIGRATE_END = 6
AMDSMI_EVT_NOTIF_PAGE_FAULT_START = 7
AMDSMI_EVT_NOTIF_PAGE_FAULT_END = 8
AMDSMI_EVT_NOTIF_QUEUE_EVICTION = 9
AMDSMI_EVT_NOTIF_QUEUE_RESTORE = 10
AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU = 11
AMDSMI_EVT_NOTIF_PROCESS_START = 12
AMDSMI_EVT_NOTIF_PROCESS_END = 13
AMDSMI_EVT_NOTIF_LAST = 13
amdsmi_evt_notification_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_evt_notification_data_t(Structure):
    pass

struct_amdsmi_evt_notification_data_t._pack_ = 1 # source:False
struct_amdsmi_evt_notification_data_t._layout_ = 'ms'
struct_amdsmi_evt_notification_data_t._fields_ = [
    ('processor_handle', ctypes.POINTER(None)),
    ('event', amdsmi_evt_notification_type_t),
    ('message', ctypes.c_char * 256),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_evt_notification_data_t = struct_amdsmi_evt_notification_data_t

# values for enumeration 'amdsmi_temperature_metric_t'
amdsmi_temperature_metric_t__enumvalues = {
    0: 'AMDSMI_TEMP_CURRENT',
    0: 'AMDSMI_TEMP_FIRST',
    1: 'AMDSMI_TEMP_MAX',
    2: 'AMDSMI_TEMP_MIN',
    3: 'AMDSMI_TEMP_MAX_HYST',
    4: 'AMDSMI_TEMP_MIN_HYST',
    5: 'AMDSMI_TEMP_CRITICAL',
    6: 'AMDSMI_TEMP_CRITICAL_HYST',
    7: 'AMDSMI_TEMP_EMERGENCY',
    8: 'AMDSMI_TEMP_EMERGENCY_HYST',
    9: 'AMDSMI_TEMP_CRIT_MIN',
    10: 'AMDSMI_TEMP_CRIT_MIN_HYST',
    11: 'AMDSMI_TEMP_OFFSET',
    12: 'AMDSMI_TEMP_LOWEST',
    13: 'AMDSMI_TEMP_HIGHEST',
    14: 'AMDSMI_TEMP_SHUTDOWN',
    14: 'AMDSMI_TEMP_LAST',
}
AMDSMI_TEMP_CURRENT = 0
AMDSMI_TEMP_FIRST = 0
AMDSMI_TEMP_MAX = 1
AMDSMI_TEMP_MIN = 2
AMDSMI_TEMP_MAX_HYST = 3
AMDSMI_TEMP_MIN_HYST = 4
AMDSMI_TEMP_CRITICAL = 5
AMDSMI_TEMP_CRITICAL_HYST = 6
AMDSMI_TEMP_EMERGENCY = 7
AMDSMI_TEMP_EMERGENCY_HYST = 8
AMDSMI_TEMP_CRIT_MIN = 9
AMDSMI_TEMP_CRIT_MIN_HYST = 10
AMDSMI_TEMP_OFFSET = 11
AMDSMI_TEMP_LOWEST = 12
AMDSMI_TEMP_HIGHEST = 13
AMDSMI_TEMP_SHUTDOWN = 14
AMDSMI_TEMP_LAST = 14
amdsmi_temperature_metric_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_voltage_metric_t'
amdsmi_voltage_metric_t__enumvalues = {
    0: 'AMDSMI_VOLT_CURRENT',
    0: 'AMDSMI_VOLT_FIRST',
    1: 'AMDSMI_VOLT_MAX',
    2: 'AMDSMI_VOLT_MIN_CRIT',
    3: 'AMDSMI_VOLT_MIN',
    4: 'AMDSMI_VOLT_MAX_CRIT',
    5: 'AMDSMI_VOLT_AVERAGE',
    6: 'AMDSMI_VOLT_LOWEST',
    7: 'AMDSMI_VOLT_HIGHEST',
    7: 'AMDSMI_VOLT_LAST',
}
AMDSMI_VOLT_CURRENT = 0
AMDSMI_VOLT_FIRST = 0
AMDSMI_VOLT_MAX = 1
AMDSMI_VOLT_MIN_CRIT = 2
AMDSMI_VOLT_MIN = 3
AMDSMI_VOLT_MAX_CRIT = 4
AMDSMI_VOLT_AVERAGE = 5
AMDSMI_VOLT_LOWEST = 6
AMDSMI_VOLT_HIGHEST = 7
AMDSMI_VOLT_LAST = 7
amdsmi_voltage_metric_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_voltage_type_t'
amdsmi_voltage_type_t__enumvalues = {
    0: 'AMDSMI_VOLT_TYPE_FIRST',
    0: 'AMDSMI_VOLT_TYPE_VDDGFX',
    1: 'AMDSMI_VOLT_TYPE_VDDBOARD',
    1: 'AMDSMI_VOLT_TYPE_LAST',
    4294967295: 'AMDSMI_VOLT_TYPE_INVALID',
}
AMDSMI_VOLT_TYPE_FIRST = 0
AMDSMI_VOLT_TYPE_VDDGFX = 0
AMDSMI_VOLT_TYPE_VDDBOARD = 1
AMDSMI_VOLT_TYPE_LAST = 1
AMDSMI_VOLT_TYPE_INVALID = 4294967295
amdsmi_voltage_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_power_profile_preset_masks_t'
amdsmi_power_profile_preset_masks_t__enumvalues = {
    1: 'AMDSMI_PWR_PROF_PRST_CUSTOM_MASK',
    2: 'AMDSMI_PWR_PROF_PRST_VIDEO_MASK',
    4: 'AMDSMI_PWR_PROF_PRST_POWER_SAVING_MASK',
    8: 'AMDSMI_PWR_PROF_PRST_COMPUTE_MASK',
    16: 'AMDSMI_PWR_PROF_PRST_VR_MASK',
    32: 'AMDSMI_PWR_PROF_PRST_3D_FULL_SCR_MASK',
    64: 'AMDSMI_PWR_PROF_PRST_BOOTUP_DEFAULT',
    64: 'AMDSMI_PWR_PROF_PRST_LAST',
    18446744073709551615: 'AMDSMI_PWR_PROF_PRST_INVALID',
}
AMDSMI_PWR_PROF_PRST_CUSTOM_MASK = 1
AMDSMI_PWR_PROF_PRST_VIDEO_MASK = 2
AMDSMI_PWR_PROF_PRST_POWER_SAVING_MASK = 4
AMDSMI_PWR_PROF_PRST_COMPUTE_MASK = 8
AMDSMI_PWR_PROF_PRST_VR_MASK = 16
AMDSMI_PWR_PROF_PRST_3D_FULL_SCR_MASK = 32
AMDSMI_PWR_PROF_PRST_BOOTUP_DEFAULT = 64
AMDSMI_PWR_PROF_PRST_LAST = 64
AMDSMI_PWR_PROF_PRST_INVALID = 18446744073709551615
amdsmi_power_profile_preset_masks_t = ctypes.c_uint64 # enum

# values for enumeration 'amdsmi_gpu_block_t'
amdsmi_gpu_block_t__enumvalues = {
    0: 'AMDSMI_GPU_BLOCK_INVALID',
    1: 'AMDSMI_GPU_BLOCK_FIRST',
    1: 'AMDSMI_GPU_BLOCK_UMC',
    2: 'AMDSMI_GPU_BLOCK_SDMA',
    4: 'AMDSMI_GPU_BLOCK_GFX',
    8: 'AMDSMI_GPU_BLOCK_MMHUB',
    16: 'AMDSMI_GPU_BLOCK_ATHUB',
    32: 'AMDSMI_GPU_BLOCK_PCIE_BIF',
    64: 'AMDSMI_GPU_BLOCK_HDP',
    128: 'AMDSMI_GPU_BLOCK_XGMI_WAFL',
    256: 'AMDSMI_GPU_BLOCK_DF',
    512: 'AMDSMI_GPU_BLOCK_SMN',
    1024: 'AMDSMI_GPU_BLOCK_SEM',
    2048: 'AMDSMI_GPU_BLOCK_MP0',
    4096: 'AMDSMI_GPU_BLOCK_MP1',
    8192: 'AMDSMI_GPU_BLOCK_FUSE',
    16384: 'AMDSMI_GPU_BLOCK_MCA',
    32768: 'AMDSMI_GPU_BLOCK_VCN',
    65536: 'AMDSMI_GPU_BLOCK_JPEG',
    131072: 'AMDSMI_GPU_BLOCK_IH',
    262144: 'AMDSMI_GPU_BLOCK_MPIO',
    524288: 'AMDSMI_GPU_BLOCK_MMSCH',
    1048576: 'AMDSMI_GPU_BLOCK_MP5',
    2097152: 'AMDSMI_GPU_BLOCK_ATU',
    4194304: 'AMDSMI_GPU_BLOCK_DACC_BE',
    8388608: 'AMDSMI_GPU_BLOCK_ECLR',
    16777216: 'AMDSMI_GPU_BLOCK_KPX_SERDES',
    33554432: 'AMDSMI_GPU_BLOCK_LSDMA',
    67108864: 'AMDSMI_GPU_BLOCK_MPART',
    134217728: 'AMDSMI_GPU_BLOCK_MPIFOE',
    268435456: 'AMDSMI_GPU_BLOCK_MPRAS',
    536870912: 'AMDSMI_GPU_BLOCK_NBIF',
    1073741824: 'AMDSMI_GPU_BLOCK_NBIO',
    2147483648: 'AMDSMI_GPU_BLOCK_OXRP',
    4294967296: 'AMDSMI_GPU_BLOCK_PCIE_PL',
    8589934592: 'AMDSMI_GPU_BLOCK_PCS_XGMI',
    17179869184: 'AMDSMI_GPU_BLOCK_PIE',
    34359738368: 'AMDSMI_GPU_BLOCK_CS',
    68719476736: 'AMDSMI_GPU_BLOCK_SHUB',
    137438953472: 'AMDSMI_GPU_BLOCK_SSBDCI',
    274877906944: 'AMDSMI_GPU_BLOCK_UCIE_PCS',
    274877906944: 'AMDSMI_GPU_BLOCK_LAST',
    9223372036854775808: 'AMDSMI_GPU_BLOCK_RESERVED',
}
AMDSMI_GPU_BLOCK_INVALID = 0
AMDSMI_GPU_BLOCK_FIRST = 1
AMDSMI_GPU_BLOCK_UMC = 1
AMDSMI_GPU_BLOCK_SDMA = 2
AMDSMI_GPU_BLOCK_GFX = 4
AMDSMI_GPU_BLOCK_MMHUB = 8
AMDSMI_GPU_BLOCK_ATHUB = 16
AMDSMI_GPU_BLOCK_PCIE_BIF = 32
AMDSMI_GPU_BLOCK_HDP = 64
AMDSMI_GPU_BLOCK_XGMI_WAFL = 128
AMDSMI_GPU_BLOCK_DF = 256
AMDSMI_GPU_BLOCK_SMN = 512
AMDSMI_GPU_BLOCK_SEM = 1024
AMDSMI_GPU_BLOCK_MP0 = 2048
AMDSMI_GPU_BLOCK_MP1 = 4096
AMDSMI_GPU_BLOCK_FUSE = 8192
AMDSMI_GPU_BLOCK_MCA = 16384
AMDSMI_GPU_BLOCK_VCN = 32768
AMDSMI_GPU_BLOCK_JPEG = 65536
AMDSMI_GPU_BLOCK_IH = 131072
AMDSMI_GPU_BLOCK_MPIO = 262144
AMDSMI_GPU_BLOCK_MMSCH = 524288
AMDSMI_GPU_BLOCK_MP5 = 1048576
AMDSMI_GPU_BLOCK_ATU = 2097152
AMDSMI_GPU_BLOCK_DACC_BE = 4194304
AMDSMI_GPU_BLOCK_ECLR = 8388608
AMDSMI_GPU_BLOCK_KPX_SERDES = 16777216
AMDSMI_GPU_BLOCK_LSDMA = 33554432
AMDSMI_GPU_BLOCK_MPART = 67108864
AMDSMI_GPU_BLOCK_MPIFOE = 134217728
AMDSMI_GPU_BLOCK_MPRAS = 268435456
AMDSMI_GPU_BLOCK_NBIF = 536870912
AMDSMI_GPU_BLOCK_NBIO = 1073741824
AMDSMI_GPU_BLOCK_OXRP = 2147483648
AMDSMI_GPU_BLOCK_PCIE_PL = 4294967296
AMDSMI_GPU_BLOCK_PCS_XGMI = 8589934592
AMDSMI_GPU_BLOCK_PIE = 17179869184
AMDSMI_GPU_BLOCK_CS = 34359738368
AMDSMI_GPU_BLOCK_SHUB = 68719476736
AMDSMI_GPU_BLOCK_SSBDCI = 137438953472
AMDSMI_GPU_BLOCK_UCIE_PCS = 274877906944
AMDSMI_GPU_BLOCK_LAST = 274877906944
AMDSMI_GPU_BLOCK_RESERVED = 9223372036854775808
amdsmi_gpu_block_t = ctypes.c_uint64 # enum

# values for enumeration 'amdsmi_clk_limit_type_t'
amdsmi_clk_limit_type_t__enumvalues = {
    0: 'AMDSMI_CLK_LIMIT_MIN',
    1: 'AMDSMI_CLK_LIMIT_MAX',
    0: 'CLK_LIMIT_MIN',
    1: 'CLK_LIMIT_MAX',
}
AMDSMI_CLK_LIMIT_MIN = 0
AMDSMI_CLK_LIMIT_MAX = 1
CLK_LIMIT_MIN = 0
CLK_LIMIT_MAX = 1
amdsmi_clk_limit_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_cper_sev_t'
amdsmi_cper_sev_t__enumvalues = {
    0: 'AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED',
    1: 'AMDSMI_CPER_SEV_FATAL',
    2: 'AMDSMI_CPER_SEV_NON_FATAL_CORRECTED',
    3: 'AMDSMI_CPER_SEV_NUM',
    10: 'AMDSMI_CPER_SEV_UNUSED',
}
AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED = 0
AMDSMI_CPER_SEV_FATAL = 1
AMDSMI_CPER_SEV_NON_FATAL_CORRECTED = 2
AMDSMI_CPER_SEV_NUM = 3
AMDSMI_CPER_SEV_UNUSED = 10
amdsmi_cper_sev_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_cper_notify_type_t'
amdsmi_cper_notify_type_t__enumvalues = {
    4976123370175105969: 'AMDSMI_CPER_NOTIFY_TYPE_CMC',
    5356425115412803478: 'AMDSMI_CPER_NOTIFY_TYPE_CPE',
    5531987820403847166: 'AMDSMI_CPER_NOTIFY_TYPE_MCE',
    5619395120325705759: 'AMDSMI_CPER_NOTIFY_TYPE_PCIE',
    4992964802890589160: 'AMDSMI_CPER_NOTIFY_TYPE_INIT',
    4812579876830546431: 'AMDSMI_CPER_NOTIFY_TYPE_NMI',
    4655221457236894822: 'AMDSMI_CPER_NOTIFY_TYPE_BOOT',
    5487573144795207569: 'AMDSMI_CPER_NOTIFY_TYPE_DMAR',
    1289362001033197706: 'AMDSMI_CPER_NOTIFY_TYPE_SEA',
    5658685719731260545: 'AMDSMI_CPER_NOTIFY_TYPE_SEI',
    4761520883332928940: 'AMDSMI_CPER_NOTIFY_TYPE_PEI',
    5306157213770398665: 'AMDSMI_CPER_NOTIFY_TYPE_CXL_COMPONENT',
}
AMDSMI_CPER_NOTIFY_TYPE_CMC = 4976123370175105969
AMDSMI_CPER_NOTIFY_TYPE_CPE = 5356425115412803478
AMDSMI_CPER_NOTIFY_TYPE_MCE = 5531987820403847166
AMDSMI_CPER_NOTIFY_TYPE_PCIE = 5619395120325705759
AMDSMI_CPER_NOTIFY_TYPE_INIT = 4992964802890589160
AMDSMI_CPER_NOTIFY_TYPE_NMI = 4812579876830546431
AMDSMI_CPER_NOTIFY_TYPE_BOOT = 4655221457236894822
AMDSMI_CPER_NOTIFY_TYPE_DMAR = 5487573144795207569
AMDSMI_CPER_NOTIFY_TYPE_SEA = 1289362001033197706
AMDSMI_CPER_NOTIFY_TYPE_SEI = 5658685719731260545
AMDSMI_CPER_NOTIFY_TYPE_PEI = 4761520883332928940
AMDSMI_CPER_NOTIFY_TYPE_CXL_COMPONENT = 5306157213770398665
amdsmi_cper_notify_type_t = ctypes.c_uint64 # enum
class struct_amdsmi_gpu_ras_policy_v4_0_t(Structure):
    pass

struct_amdsmi_gpu_ras_policy_v4_0_t._pack_ = 1 # source:False
struct_amdsmi_gpu_ras_policy_v4_0_t._layout_ = 'ms'
struct_amdsmi_gpu_ras_policy_v4_0_t._fields_ = [
    ('dram_non_critical_region_threshold', ctypes.c_uint16),
    ('dram_critical_region_threshold', ctypes.c_uint16),
]

amdsmi_gpu_ras_policy_v4_0_t = struct_amdsmi_gpu_ras_policy_v4_0_t
class struct_amdsmi_gpu_ras_policy_info_t(Structure):
    pass

class union_policy_data_(Union):
    pass

union_policy_data_._pack_ = 1 # source:False
union_policy_data_._layout_ = 'ms'
union_policy_data_._fields_ = [
    ('v4_0', amdsmi_gpu_ras_policy_v4_0_t),
    ('info', ctypes.c_uint64 * 5),
]

struct_amdsmi_gpu_ras_policy_info_t._pack_ = 1 # source:False
struct_amdsmi_gpu_ras_policy_info_t._layout_ = 'ms'
struct_amdsmi_gpu_ras_policy_info_t._fields_ = [
    ('major_version', ctypes.c_ubyte),
    ('minor_version', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 6),
    ('policy_data', union_policy_data_),
]

amdsmi_gpu_ras_policy_info_t = struct_amdsmi_gpu_ras_policy_info_t

# values for enumeration 'amdsmi_ras_err_state_t'
amdsmi_ras_err_state_t__enumvalues = {
    0: 'AMDSMI_RAS_ERR_STATE_NONE',
    1: 'AMDSMI_RAS_ERR_STATE_DISABLED',
    2: 'AMDSMI_RAS_ERR_STATE_PARITY',
    3: 'AMDSMI_RAS_ERR_STATE_SING_C',
    4: 'AMDSMI_RAS_ERR_STATE_MULT_UC',
    5: 'AMDSMI_RAS_ERR_STATE_POISON',
    6: 'AMDSMI_RAS_ERR_STATE_ENABLED',
    6: 'AMDSMI_RAS_ERR_STATE_LAST',
    4294967295: 'AMDSMI_RAS_ERR_STATE_INVALID',
}
AMDSMI_RAS_ERR_STATE_NONE = 0
AMDSMI_RAS_ERR_STATE_DISABLED = 1
AMDSMI_RAS_ERR_STATE_PARITY = 2
AMDSMI_RAS_ERR_STATE_SING_C = 3
AMDSMI_RAS_ERR_STATE_MULT_UC = 4
AMDSMI_RAS_ERR_STATE_POISON = 5
AMDSMI_RAS_ERR_STATE_ENABLED = 6
AMDSMI_RAS_ERR_STATE_LAST = 6
AMDSMI_RAS_ERR_STATE_INVALID = 4294967295
amdsmi_ras_err_state_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_memory_type_t'
amdsmi_memory_type_t__enumvalues = {
    0: 'AMDSMI_MEM_TYPE_FIRST',
    0: 'AMDSMI_MEM_TYPE_VRAM',
    1: 'AMDSMI_MEM_TYPE_VIS_VRAM',
    2: 'AMDSMI_MEM_TYPE_GTT',
    2: 'AMDSMI_MEM_TYPE_LAST',
}
AMDSMI_MEM_TYPE_FIRST = 0
AMDSMI_MEM_TYPE_VRAM = 0
AMDSMI_MEM_TYPE_VIS_VRAM = 1
AMDSMI_MEM_TYPE_GTT = 2
AMDSMI_MEM_TYPE_LAST = 2
amdsmi_memory_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_freq_ind_t'
amdsmi_freq_ind_t__enumvalues = {
    0: 'AMDSMI_FREQ_IND_MIN',
    1: 'AMDSMI_FREQ_IND_MAX',
    4294967295: 'AMDSMI_FREQ_IND_INVALID',
}
AMDSMI_FREQ_IND_MIN = 0
AMDSMI_FREQ_IND_MAX = 1
AMDSMI_FREQ_IND_INVALID = 4294967295
amdsmi_freq_ind_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_xgmi_status_t'
amdsmi_xgmi_status_t__enumvalues = {
    0: 'AMDSMI_XGMI_STATUS_NO_ERRORS',
    1: 'AMDSMI_XGMI_STATUS_ERROR',
    2: 'AMDSMI_XGMI_STATUS_MULTIPLE_ERRORS',
}
AMDSMI_XGMI_STATUS_NO_ERRORS = 0
AMDSMI_XGMI_STATUS_ERROR = 1
AMDSMI_XGMI_STATUS_MULTIPLE_ERRORS = 2
amdsmi_xgmi_status_t = ctypes.c_uint32 # enum
amdsmi_bit_field_t = ctypes.c_uint64

# values for enumeration 'amdsmi_memory_page_status_t'
amdsmi_memory_page_status_t__enumvalues = {
    0: 'AMDSMI_MEM_PAGE_STATUS_RESERVED',
    1: 'AMDSMI_MEM_PAGE_STATUS_PENDING',
    2: 'AMDSMI_MEM_PAGE_STATUS_UNRESERVABLE',
}
AMDSMI_MEM_PAGE_STATUS_RESERVED = 0
AMDSMI_MEM_PAGE_STATUS_PENDING = 1
AMDSMI_MEM_PAGE_STATUS_UNRESERVABLE = 2
amdsmi_memory_page_status_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_utilization_counter_type_t'
amdsmi_utilization_counter_type_t__enumvalues = {
    0: 'AMDSMI_UTILIZATION_COUNTER_FIRST',
    0: 'AMDSMI_COARSE_GRAIN_GFX_ACTIVITY',
    1: 'AMDSMI_COARSE_GRAIN_MEM_ACTIVITY',
    2: 'AMDSMI_COARSE_DECODER_ACTIVITY',
    100: 'AMDSMI_FINE_GRAIN_GFX_ACTIVITY',
    101: 'AMDSMI_FINE_GRAIN_MEM_ACTIVITY',
    102: 'AMDSMI_FINE_DECODER_ACTIVITY',
    102: 'AMDSMI_UTILIZATION_COUNTER_LAST',
}
AMDSMI_UTILIZATION_COUNTER_FIRST = 0
AMDSMI_COARSE_GRAIN_GFX_ACTIVITY = 0
AMDSMI_COARSE_GRAIN_MEM_ACTIVITY = 1
AMDSMI_COARSE_DECODER_ACTIVITY = 2
AMDSMI_FINE_GRAIN_GFX_ACTIVITY = 100
AMDSMI_FINE_GRAIN_MEM_ACTIVITY = 101
AMDSMI_FINE_DECODER_ACTIVITY = 102
AMDSMI_UTILIZATION_COUNTER_LAST = 102
amdsmi_utilization_counter_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_utilization_counter_t(Structure):
    pass

struct_amdsmi_utilization_counter_t._pack_ = 1 # source:False
struct_amdsmi_utilization_counter_t._layout_ = 'ms'
struct_amdsmi_utilization_counter_t._fields_ = [
    ('type', amdsmi_utilization_counter_type_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('value', ctypes.c_uint64),
    ('fine_value', ctypes.c_uint64 * 4),
    ('fine_value_count', ctypes.c_uint16),
    ('PADDING_1', ctypes.c_ubyte * 6),
]

amdsmi_utilization_counter_t = struct_amdsmi_utilization_counter_t
class struct_amdsmi_retired_page_record_t(Structure):
    pass

struct_amdsmi_retired_page_record_t._pack_ = 1 # source:False
struct_amdsmi_retired_page_record_t._layout_ = 'ms'
struct_amdsmi_retired_page_record_t._fields_ = [
    ('page_address', ctypes.c_uint64),
    ('page_size', ctypes.c_uint64),
    ('status', amdsmi_memory_page_status_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_retired_page_record_t = struct_amdsmi_retired_page_record_t
class struct_amdsmi_power_profile_status_t(Structure):
    pass

struct_amdsmi_power_profile_status_t._pack_ = 1 # source:False
struct_amdsmi_power_profile_status_t._layout_ = 'ms'
struct_amdsmi_power_profile_status_t._fields_ = [
    ('available_profiles', ctypes.c_uint64),
    ('current', amdsmi_power_profile_preset_masks_t),
    ('num_profiles', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_power_profile_status_t = struct_amdsmi_power_profile_status_t
class struct_amdsmi_frequencies_t(Structure):
    pass

struct_amdsmi_frequencies_t._pack_ = 1 # source:False
struct_amdsmi_frequencies_t._layout_ = 'ms'
struct_amdsmi_frequencies_t._fields_ = [
    ('has_deep_sleep', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte * 3),
    ('num_supported', ctypes.c_uint32),
    ('current', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('frequency', ctypes.c_uint64 * 33),
]

amdsmi_frequencies_t = struct_amdsmi_frequencies_t
class struct_amdsmi_dpm_policy_entry_t(Structure):
    pass

struct_amdsmi_dpm_policy_entry_t._pack_ = 1 # source:False
struct_amdsmi_dpm_policy_entry_t._layout_ = 'ms'
struct_amdsmi_dpm_policy_entry_t._fields_ = [
    ('policy_id', ctypes.c_uint32),
    ('policy_description', ctypes.c_char * 256),
]

amdsmi_dpm_policy_entry_t = struct_amdsmi_dpm_policy_entry_t
class struct_amdsmi_dpm_policy_t(Structure):
    pass

struct_amdsmi_dpm_policy_t._pack_ = 1 # source:False
struct_amdsmi_dpm_policy_t._layout_ = 'ms'
struct_amdsmi_dpm_policy_t._fields_ = [
    ('num_supported', ctypes.c_uint32),
    ('current', ctypes.c_uint32),
    ('policies', struct_amdsmi_dpm_policy_entry_t * 32),
]

amdsmi_dpm_policy_t = struct_amdsmi_dpm_policy_t
class struct_amdsmi_pcie_bandwidth_t(Structure):
    pass

struct_amdsmi_pcie_bandwidth_t._pack_ = 1 # source:False
struct_amdsmi_pcie_bandwidth_t._layout_ = 'ms'
struct_amdsmi_pcie_bandwidth_t._fields_ = [
    ('transfer_rate', amdsmi_frequencies_t),
    ('lanes', ctypes.c_uint32 * 33),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_pcie_bandwidth_t = struct_amdsmi_pcie_bandwidth_t
class struct_amdsmi_version_t(Structure):
    pass

struct_amdsmi_version_t._pack_ = 1 # source:False
struct_amdsmi_version_t._layout_ = 'ms'
struct_amdsmi_version_t._fields_ = [
    ('major', ctypes.c_uint32),
    ('minor', ctypes.c_uint32),
    ('release', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('build', ctypes.POINTER(ctypes.c_char)),
]

amdsmi_version_t = struct_amdsmi_version_t
class struct_amdsmi_od_vddc_point_t(Structure):
    pass

struct_amdsmi_od_vddc_point_t._pack_ = 1 # source:False
struct_amdsmi_od_vddc_point_t._layout_ = 'ms'
struct_amdsmi_od_vddc_point_t._fields_ = [
    ('frequency', ctypes.c_uint64),
    ('voltage', ctypes.c_uint64),
]

amdsmi_od_vddc_point_t = struct_amdsmi_od_vddc_point_t
class struct_amdsmi_freq_volt_region_t(Structure):
    _pack_ = 1 # source:False
    _layout_ = 'ms'
    _fields_ = [
    ('freq_range', amdsmi_range_t),
    ('volt_range', amdsmi_range_t),
     ]

amdsmi_freq_volt_region_t = struct_amdsmi_freq_volt_region_t
class struct_amdsmi_od_volt_curve_t(Structure):
    _pack_ = 1 # source:False
    _layout_ = 'ms'
    _fields_ = [
    ('vc_points', struct_amdsmi_od_vddc_point_t * 3),
     ]

amdsmi_od_volt_curve_t = struct_amdsmi_od_volt_curve_t
class struct_amdsmi_od_volt_freq_data_t(Structure):
    pass

struct_amdsmi_od_volt_freq_data_t._pack_ = 1 # source:False
struct_amdsmi_od_volt_freq_data_t._layout_ = 'ms'
struct_amdsmi_od_volt_freq_data_t._fields_ = [
    ('curr_sclk_range', amdsmi_range_t),
    ('curr_mclk_range', amdsmi_range_t),
    ('curr_fclk_range', amdsmi_range_t),
    ('sclk_freq_limits', amdsmi_range_t),
    ('mclk_freq_limits', amdsmi_range_t),
    ('fclk_freq_limits', amdsmi_range_t),
    ('curve', amdsmi_od_volt_curve_t),
    ('num_regions', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_od_volt_freq_data_t = struct_amdsmi_od_volt_freq_data_t
class struct_amd_metrics_table_header_t(Structure):
    pass

struct_amd_metrics_table_header_t._pack_ = 1 # source:False
struct_amd_metrics_table_header_t._layout_ = 'ms'
struct_amd_metrics_table_header_t._fields_ = [
    ('structure_size', ctypes.c_uint16),
    ('format_revision', ctypes.c_ubyte),
    ('content_revision', ctypes.c_ubyte),
]

amd_metrics_table_header_t = struct_amd_metrics_table_header_t
class struct_amdsmi_gpu_xcp_metrics_t(Structure):
    pass

struct_amdsmi_gpu_xcp_metrics_t._pack_ = 1 # source:False
struct_amdsmi_gpu_xcp_metrics_t._layout_ = 'ms'
struct_amdsmi_gpu_xcp_metrics_t._fields_ = [
    ('gfx_busy_inst', ctypes.c_uint32 * 8),
    ('jpeg_busy', ctypes.c_uint16 * 40),
    ('vcn_busy', ctypes.c_uint16 * 4),
    ('gfx_busy_acc', ctypes.c_uint64 * 8),
    ('gfx_below_host_limit_acc', ctypes.c_uint64 * 8),
    ('gfx_below_host_limit_ppt_acc', ctypes.c_uint64 * 8),
    ('gfx_below_host_limit_thm_acc', ctypes.c_uint64 * 8),
    ('gfx_low_utilization_acc', ctypes.c_uint64 * 8),
    ('gfx_below_host_limit_total_acc', ctypes.c_uint64 * 8),
    ('temperature_xcd', ctypes.c_uint16 * 8),
]

amdsmi_gpu_xcp_metrics_t = struct_amdsmi_gpu_xcp_metrics_t
class struct_amdsmi_apu_metrics_t(Structure):
    pass

struct_amdsmi_apu_metrics_t._pack_ = 1 # source:False
struct_amdsmi_apu_metrics_t._layout_ = 'ms'
struct_amdsmi_apu_metrics_t._fields_ = [
    ('temperature_gfx', ctypes.c_uint16),
    ('temperature_soc', ctypes.c_uint16),
    ('temperature_core', ctypes.c_uint16 * 16),
    ('temperature_l3', ctypes.c_uint16 * 2),
    ('temperature_skin', ctypes.c_uint16),
    ('average_gfx_activity', ctypes.c_uint16),
    ('average_mm_activity', ctypes.c_uint16),
    ('average_vcn_activity', ctypes.c_uint16),
    ('average_ipu_activity', ctypes.c_uint16 * 8),
    ('average_core_c0_activity', ctypes.c_uint16 * 16),
    ('average_dram_reads', ctypes.c_uint16),
    ('average_dram_writes', ctypes.c_uint16),
    ('average_ipu_reads', ctypes.c_uint16),
    ('average_ipu_writes', ctypes.c_uint16),
    ('average_socket_power', ctypes.c_uint32),
    ('average_cpu_power', ctypes.c_uint16),
    ('average_soc_power', ctypes.c_uint16),
    ('average_gfx_power', ctypes.c_uint32),
    ('average_core_power', ctypes.c_uint16 * 16),
    ('average_ipu_power', ctypes.c_uint16),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('average_apu_power', ctypes.c_uint32),
    ('average_dgpu_power', ctypes.c_uint32),
    ('average_all_core_power', ctypes.c_uint32),
    ('average_sys_power', ctypes.c_uint16),
    ('stapm_power_limit', ctypes.c_uint16),
    ('current_stapm_power_limit', ctypes.c_uint16),
    ('average_gfxclk_frequency', ctypes.c_uint16),
    ('average_socclk_frequency', ctypes.c_uint16),
    ('average_uclk_frequency', ctypes.c_uint16),
    ('average_fclk_frequency', ctypes.c_uint16),
    ('average_vclk_frequency', ctypes.c_uint16),
    ('average_dclk_frequency', ctypes.c_uint16),
    ('average_vpeclk_frequency', ctypes.c_uint16),
    ('average_ipuclk_frequency', ctypes.c_uint16),
    ('average_mpipu_frequency', ctypes.c_uint16),
    ('current_gfxclk', ctypes.c_uint16),
    ('current_socclk', ctypes.c_uint16),
    ('current_uclk', ctypes.c_uint16),
    ('current_fclk', ctypes.c_uint16),
    ('current_vclk', ctypes.c_uint16),
    ('current_dclk', ctypes.c_uint16),
    ('current_coreclk', ctypes.c_uint16 * 16),
    ('current_l3clk', ctypes.c_uint16 * 2),
    ('current_core_maxfreq', ctypes.c_uint16),
    ('current_gfx_maxfreq', ctypes.c_uint16),
    ('throttle_status', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('indep_throttle_status', ctypes.c_uint64),
    ('throttle_residency_prochot', ctypes.c_uint32),
    ('throttle_residency_spl', ctypes.c_uint32),
    ('throttle_residency_fppt', ctypes.c_uint32),
    ('throttle_residency_sppt', ctypes.c_uint32),
    ('throttle_residency_thm_core', ctypes.c_uint32),
    ('throttle_residency_thm_gfx', ctypes.c_uint32),
    ('throttle_residency_thm_soc', ctypes.c_uint32),
    ('fan_pwm', ctypes.c_uint16),
    ('average_temperature_gfx', ctypes.c_uint16),
    ('average_temperature_soc', ctypes.c_uint16),
    ('average_temperature_core', ctypes.c_uint16 * 16),
    ('average_temperature_l3', ctypes.c_uint16 * 2),
    ('average_cpu_voltage', ctypes.c_uint16),
    ('average_soc_voltage', ctypes.c_uint16),
    ('average_gfx_voltage', ctypes.c_uint16),
    ('average_cpu_current', ctypes.c_uint16),
    ('average_soc_current', ctypes.c_uint16),
    ('average_gfx_current', ctypes.c_uint16),
    ('PADDING_2', ctypes.c_ubyte * 2),
    ('time_filter_alphavalue', ctypes.c_uint32),
]

amdsmi_apu_metrics_t = struct_amdsmi_apu_metrics_t
class struct_amdsmi_gpu_metrics_t(Structure):
    pass

struct_amdsmi_gpu_metrics_t._pack_ = 1 # source:False
struct_amdsmi_gpu_metrics_t._layout_ = 'ms'
struct_amdsmi_gpu_metrics_t._fields_ = [
    ('common_header', amd_metrics_table_header_t),
    ('temperature_edge', ctypes.c_uint16),
    ('temperature_hotspot', ctypes.c_uint16),
    ('temperature_mem', ctypes.c_uint16),
    ('temperature_vrgfx', ctypes.c_uint16),
    ('temperature_vrsoc', ctypes.c_uint16),
    ('temperature_vrmem', ctypes.c_uint16),
    ('average_gfx_activity', ctypes.c_uint16),
    ('average_umc_activity', ctypes.c_uint16),
    ('average_mm_activity', ctypes.c_uint16),
    ('average_socket_power', ctypes.c_uint16),
    ('energy_accumulator', ctypes.c_uint64),
    ('system_clock_counter', ctypes.c_uint64),
    ('average_gfxclk_frequency', ctypes.c_uint16),
    ('average_socclk_frequency', ctypes.c_uint16),
    ('average_uclk_frequency', ctypes.c_uint16),
    ('average_vclk0_frequency', ctypes.c_uint16),
    ('average_dclk0_frequency', ctypes.c_uint16),
    ('average_vclk1_frequency', ctypes.c_uint16),
    ('average_dclk1_frequency', ctypes.c_uint16),
    ('current_gfxclk', ctypes.c_uint16),
    ('current_socclk', ctypes.c_uint16),
    ('current_uclk', ctypes.c_uint16),
    ('current_vclk0', ctypes.c_uint16),
    ('current_dclk0', ctypes.c_uint16),
    ('current_vclk1', ctypes.c_uint16),
    ('current_dclk1', ctypes.c_uint16),
    ('throttle_status', ctypes.c_uint32),
    ('current_fan_speed', ctypes.c_uint16),
    ('pcie_link_width', ctypes.c_uint16),
    ('pcie_link_speed', ctypes.c_uint16),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('gfx_activity_acc', ctypes.c_uint64),
    ('mem_activity_acc', ctypes.c_uint64),
    ('temperature_hbm', ctypes.c_uint16 * 4),
    ('firmware_timestamp', ctypes.c_uint64),
    ('voltage_soc', ctypes.c_uint16),
    ('voltage_gfx', ctypes.c_uint16),
    ('voltage_mem', ctypes.c_uint16),
    ('PADDING_1', ctypes.c_ubyte * 2),
    ('indep_throttle_status', ctypes.c_uint64),
    ('current_socket_power', ctypes.c_uint16),
    ('vcn_activity', ctypes.c_uint16 * 4),
    ('PADDING_2', ctypes.c_ubyte * 2),
    ('gfxclk_lock_status', ctypes.c_uint32),
    ('xgmi_link_width', ctypes.c_uint16),
    ('xgmi_link_speed', ctypes.c_uint16),
    ('PADDING_3', ctypes.c_ubyte * 4),
    ('pcie_bandwidth_acc', ctypes.c_uint64),
    ('pcie_bandwidth_inst', ctypes.c_uint64),
    ('pcie_l0_to_recov_count_acc', ctypes.c_uint64),
    ('pcie_replay_count_acc', ctypes.c_uint64),
    ('pcie_replay_rover_count_acc', ctypes.c_uint64),
    ('xgmi_read_data_acc', ctypes.c_uint64 * 8),
    ('xgmi_write_data_acc', ctypes.c_uint64 * 8),
    ('current_gfxclks', ctypes.c_uint16 * 8),
    ('current_socclks', ctypes.c_uint16 * 4),
    ('current_vclk0s', ctypes.c_uint16 * 4),
    ('current_dclk0s', ctypes.c_uint16 * 4),
    ('jpeg_activity', ctypes.c_uint16 * 32),
    ('pcie_nak_sent_count_acc', ctypes.c_uint64),
    ('pcie_nak_rcvd_count_acc', ctypes.c_uint64),
    ('accumulation_counter', ctypes.c_uint64),
    ('prochot_residency_acc', ctypes.c_uint64),
    ('ppt_residency_acc', ctypes.c_uint64),
    ('socket_thm_residency_acc', ctypes.c_uint64),
    ('vr_thm_residency_acc', ctypes.c_uint64),
    ('hbm_thm_residency_acc', ctypes.c_uint64),
    ('num_partition', ctypes.c_uint16),
    ('PADDING_4', ctypes.c_ubyte * 6),
    ('xcp_stats', struct_amdsmi_gpu_xcp_metrics_t * 8),
    ('pcie_lc_perf_other_end_recovery', ctypes.c_uint64),
    ('vram_max_bandwidth', ctypes.c_uint64),
    ('xgmi_link_status', ctypes.c_uint16 * 8),
    ('temperature_hbm_stacks', ctypes.c_uint16 * 12),
    ('temperature_mid', ctypes.c_uint16 * 2),
    ('temperature_aid', ctypes.c_uint16 * 2),
    ('current_uclk_aid', ctypes.c_uint16 * 2),
    ('current_socclks_mid', ctypes.c_uint16 * 2),
    ('apu_metrics', ctypes.POINTER(struct_amdsmi_apu_metrics_t)),
]

amdsmi_gpu_metrics_t = struct_amdsmi_gpu_metrics_t

# values for enumeration 'amdsmi_xgmi_link_status_type_t'
amdsmi_xgmi_link_status_type_t__enumvalues = {
    0: 'AMDSMI_XGMI_LINK_DOWN',
    1: 'AMDSMI_XGMI_LINK_UP',
    2: 'AMDSMI_XGMI_LINK_DISABLE',
}
AMDSMI_XGMI_LINK_DOWN = 0
AMDSMI_XGMI_LINK_UP = 1
AMDSMI_XGMI_LINK_DISABLE = 2
amdsmi_xgmi_link_status_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_xgmi_link_status_t(Structure):
    pass

struct_amdsmi_xgmi_link_status_t._pack_ = 1 # source:False
struct_amdsmi_xgmi_link_status_t._layout_ = 'ms'
struct_amdsmi_xgmi_link_status_t._fields_ = [
    ('total_links', ctypes.c_uint32),
    ('status', amdsmi_xgmi_link_status_type_t * 8),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 7),
]

amdsmi_xgmi_link_status_t = struct_amdsmi_xgmi_link_status_t
class struct_amdsmi_name_value_t(Structure):
    pass

struct_amdsmi_name_value_t._pack_ = 1 # source:False
struct_amdsmi_name_value_t._layout_ = 'ms'
struct_amdsmi_name_value_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('value', ctypes.c_uint64),
]

amdsmi_name_value_t = struct_amdsmi_name_value_t

# values for enumeration 'amdsmi_reg_type_t'
amdsmi_reg_type_t__enumvalues = {
    0: 'AMDSMI_REG_XGMI',
    1: 'AMDSMI_REG_WAFL',
    2: 'AMDSMI_REG_PCIE',
    3: 'AMDSMI_REG_USR',
    4: 'AMDSMI_REG_USR1',
}
AMDSMI_REG_XGMI = 0
AMDSMI_REG_WAFL = 1
AMDSMI_REG_PCIE = 2
AMDSMI_REG_USR = 3
AMDSMI_REG_USR1 = 4
amdsmi_reg_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_ras_feature_t(Structure):
    pass

class struct_ras_info_(Structure):
    pass

struct_ras_info_._pack_ = 1 # source:False
struct_ras_info_._layout_ = 'ms'
struct_ras_info_._fields_ = [
    ('dram_ecc', ctypes.c_uint32, 1),
    ('sram_ecc', ctypes.c_uint32, 1),
    ('poisoning', ctypes.c_uint32, 1),
    ('rsvd', ctypes.c_uint32, 29),
]

struct_amdsmi_ras_feature_t._pack_ = 1 # source:False
struct_amdsmi_ras_feature_t._layout_ = 'ms'
struct_amdsmi_ras_feature_t._fields_ = [
    ('ras_eeprom_version', ctypes.c_uint32),
    ('ecc_correction_schema_flag', ctypes.c_uint32),
    ('ras_info', struct_ras_info_),
    ('needs_reboot', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte * 3),
]

amdsmi_ras_feature_t = struct_amdsmi_ras_feature_t
class struct_amdsmi_error_count_t(Structure):
    pass

struct_amdsmi_error_count_t._pack_ = 1 # source:False
struct_amdsmi_error_count_t._layout_ = 'ms'
struct_amdsmi_error_count_t._fields_ = [
    ('correctable_count', ctypes.c_uint64),
    ('uncorrectable_count', ctypes.c_uint64),
    ('deferred_count', ctypes.c_uint64),
    ('reserved', ctypes.c_uint64 * 5),
]

amdsmi_error_count_t = struct_amdsmi_error_count_t
class struct_amdsmi_process_info_t(Structure):
    pass

struct_amdsmi_process_info_t._pack_ = 1 # source:False
struct_amdsmi_process_info_t._layout_ = 'ms'
struct_amdsmi_process_info_t._fields_ = [
    ('process_id', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('vram_usage', ctypes.c_uint64),
    ('sdma_usage', ctypes.c_uint64),
    ('cu_occupancy', ctypes.c_uint32),
    ('evicted_time', ctypes.c_uint32),
]

amdsmi_process_info_t = struct_amdsmi_process_info_t
class struct_amdsmi_topology_nearest_t(Structure):
    pass

struct_amdsmi_topology_nearest_t._pack_ = 1 # source:False
struct_amdsmi_topology_nearest_t._layout_ = 'ms'
struct_amdsmi_topology_nearest_t._fields_ = [
    ('count', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('processor_list', ctypes.POINTER(None) * 256),
    ('reserved', ctypes.c_uint64 * 15),
]

amdsmi_topology_nearest_t = struct_amdsmi_topology_nearest_t

# values for enumeration 'amdsmi_virtualization_mode_t'
amdsmi_virtualization_mode_t__enumvalues = {
    0: 'AMDSMI_VIRTUALIZATION_MODE_UNKNOWN',
    1: 'AMDSMI_VIRTUALIZATION_MODE_BAREMETAL',
    2: 'AMDSMI_VIRTUALIZATION_MODE_HOST',
    3: 'AMDSMI_VIRTUALIZATION_MODE_GUEST',
    4: 'AMDSMI_VIRTUALIZATION_MODE_PASSTHROUGH',
}
AMDSMI_VIRTUALIZATION_MODE_UNKNOWN = 0
AMDSMI_VIRTUALIZATION_MODE_BAREMETAL = 1
AMDSMI_VIRTUALIZATION_MODE_HOST = 2
AMDSMI_VIRTUALIZATION_MODE_GUEST = 3
AMDSMI_VIRTUALIZATION_MODE_PASSTHROUGH = 4
amdsmi_virtualization_mode_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_affinity_scope_t'
amdsmi_affinity_scope_t__enumvalues = {
    0: 'AMDSMI_AFFINITY_SCOPE_NODE',
    1: 'AMDSMI_AFFINITY_SCOPE_SOCKET',
}
AMDSMI_AFFINITY_SCOPE_NODE = 0
AMDSMI_AFFINITY_SCOPE_SOCKET = 1
amdsmi_affinity_scope_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_npm_status_t'
amdsmi_npm_status_t__enumvalues = {
    0: 'AMDSMI_NPM_STATUS_DISABLED',
    1: 'AMDSMI_NPM_STATUS_ENABLED',
}
AMDSMI_NPM_STATUS_DISABLED = 0
AMDSMI_NPM_STATUS_ENABLED = 1
amdsmi_npm_status_t = ctypes.c_uint32 # enum
class struct_amdsmi_npm_info_t(Structure):
    pass

struct_amdsmi_npm_info_t._pack_ = 1 # source:False
struct_amdsmi_npm_info_t._layout_ = 'ms'
struct_amdsmi_npm_info_t._fields_ = [
    ('status', amdsmi_npm_status_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('limit', ctypes.c_uint64),
    ('ubb_power_threshold', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('max_node_power_limit', ctypes.c_uint64),
    ('current_node_power', ctypes.c_uint32),
    ('PADDING_2', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 3),
]

amdsmi_npm_info_t = struct_amdsmi_npm_info_t

# values for enumeration 'amdsmi_npm_balancing_mode_t'
amdsmi_npm_balancing_mode_t__enumvalues = {
    0: 'AMDSMI_NPM_BALANCING_MODE_INVALID',
    1: 'AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING',
    2: 'AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING',
    3: 'AMDSMI_NPM_BALANCING_MODE_MAX',
}
AMDSMI_NPM_BALANCING_MODE_INVALID = 0
AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING = 1
AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING = 2
AMDSMI_NPM_BALANCING_MODE_MAX = 3
amdsmi_npm_balancing_mode_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_compute_tray_type_t'
amdsmi_compute_tray_type_t__enumvalues = {
    0: 'AMDSMI_COMPUTE_TRAY_TYPE_UNKNOWN',
    1: 'AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_P',
    2: 'AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_R',
    3: 'AMDSMI_COMPUTE_TRAY_TYPE_TITAN',
}
AMDSMI_COMPUTE_TRAY_TYPE_UNKNOWN = 0
AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_P = 1
AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_R = 2
AMDSMI_COMPUTE_TRAY_TYPE_TITAN = 3
amdsmi_compute_tray_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_tray_info_t(Structure):
    pass

struct_amdsmi_tray_info_t._pack_ = 1 # source:False
struct_amdsmi_tray_info_t._layout_ = 'ms'
struct_amdsmi_tray_info_t._fields_ = [
    ('max_acc_per_tray', ctypes.c_uint32),
    ('tray_type', amdsmi_compute_tray_type_t),
    ('reserved', ctypes.c_uint32 * 14),
]

amdsmi_tray_info_t = struct_amdsmi_tray_info_t

# values for enumeration 'amdsmi_ptl_data_format_t'
amdsmi_ptl_data_format_t__enumvalues = {
    0: 'AMDSMI_PTL_DATA_FORMAT_I8',
    1: 'AMDSMI_PTL_DATA_FORMAT_F16',
    2: 'AMDSMI_PTL_DATA_FORMAT_BF16',
    3: 'AMDSMI_PTL_DATA_FORMAT_F32',
    4: 'AMDSMI_PTL_DATA_FORMAT_F64',
    5: 'AMDSMI_PTL_DATA_FORMAT_F8',
    6: 'AMDSMI_PTL_DATA_FORMAT_VECTOR',
    4294967295: 'AMDSMI_PTL_DATA_FORMAT_INVALID',
}
AMDSMI_PTL_DATA_FORMAT_I8 = 0
AMDSMI_PTL_DATA_FORMAT_F16 = 1
AMDSMI_PTL_DATA_FORMAT_BF16 = 2
AMDSMI_PTL_DATA_FORMAT_F32 = 3
AMDSMI_PTL_DATA_FORMAT_F64 = 4
AMDSMI_PTL_DATA_FORMAT_F8 = 5
AMDSMI_PTL_DATA_FORMAT_VECTOR = 6
AMDSMI_PTL_DATA_FORMAT_INVALID = 4294967295
amdsmi_ptl_data_format_t = ctypes.c_uint32 # enum
class struct_amdsmi_smu_fw_version_t(Structure):
    pass

struct_amdsmi_smu_fw_version_t._pack_ = 1 # source:False
struct_amdsmi_smu_fw_version_t._layout_ = 'ms'
struct_amdsmi_smu_fw_version_t._fields_ = [
    ('debug', ctypes.c_ubyte),
    ('minor', ctypes.c_ubyte),
    ('major', ctypes.c_ubyte),
    ('unused', ctypes.c_ubyte),
]

amdsmi_smu_fw_version_t = struct_amdsmi_smu_fw_version_t
class struct_amdsmi_ddr_bw_metrics_t(Structure):
    pass

struct_amdsmi_ddr_bw_metrics_t._pack_ = 1 # source:False
struct_amdsmi_ddr_bw_metrics_t._layout_ = 'ms'
struct_amdsmi_ddr_bw_metrics_t._fields_ = [
    ('max_bw', ctypes.c_uint32),
    ('utilized_bw', ctypes.c_uint32),
    ('utilized_pct', ctypes.c_uint32),
]

amdsmi_ddr_bw_metrics_t = struct_amdsmi_ddr_bw_metrics_t
class struct_amdsmi_temp_range_refresh_rate_t(Structure):
    pass

struct_amdsmi_temp_range_refresh_rate_t._pack_ = 1 # source:False
struct_amdsmi_temp_range_refresh_rate_t._layout_ = 'ms'
struct_amdsmi_temp_range_refresh_rate_t._fields_ = [
    ('range', ctypes.c_ubyte, 3),
    ('ref_rate', ctypes.c_ubyte, 1),
    ('PADDING_0', ctypes.c_uint8, 4),
]

amdsmi_temp_range_refresh_rate_t = struct_amdsmi_temp_range_refresh_rate_t
class struct_amdsmi_dimm_power_t(Structure):
    pass

struct_amdsmi_dimm_power_t._pack_ = 1 # source:False
struct_amdsmi_dimm_power_t._layout_ = 'ms'
struct_amdsmi_dimm_power_t._fields_ = [
    ('power', ctypes.c_uint16, 15),
    ('PADDING_0', ctypes.c_uint16, 1),
    ('update_rate', ctypes.c_uint16, 9),
    ('PADDING_1', ctypes.c_uint16, 7),
    ('dimm_addr', ctypes.c_uint16, 8),
    ('PADDING_2', ctypes.c_uint16, 8),
]

amdsmi_dimm_power_t = struct_amdsmi_dimm_power_t
class struct_amdsmi_dimm_thermal_t(Structure):
    pass

struct_amdsmi_dimm_thermal_t._pack_ = 1 # source:False
struct_amdsmi_dimm_thermal_t._layout_ = 'ms'
struct_amdsmi_dimm_thermal_t._fields_ = [
    ('sensor', ctypes.c_uint16, 11),
    ('PADDING_0', ctypes.c_uint16, 5),
    ('update_rate', ctypes.c_uint16, 9),
    ('PADDING_1', ctypes.c_uint16, 7),
    ('dimm_addr', ctypes.c_uint16, 8),
    ('PADDING_2', ctypes.c_uint16, 8),
    ('PADDING_2_1', ctypes.c_uint16, 16),
    ('temp', ctypes.c_float),
]

amdsmi_dimm_thermal_t = struct_amdsmi_dimm_thermal_t

# values for enumeration 'amdsmi_io_bw_encoding_t'
amdsmi_io_bw_encoding_t__enumvalues = {
    1: 'AMDSMI_AGG_BW0',
    2: 'AMDSMI_RD_BW0',
    4: 'AMDSMI_WR_BW0',
    1: 'AGG_BW0',
    2: 'RD_BW0',
    4: 'WR_BW0',
}
AMDSMI_AGG_BW0 = 1
AMDSMI_RD_BW0 = 2
AMDSMI_WR_BW0 = 4
AGG_BW0 = 1
RD_BW0 = 2
WR_BW0 = 4
amdsmi_io_bw_encoding_t = ctypes.c_uint32 # enum
class struct_amdsmi_link_id_bw_type_t(Structure):
    pass

struct_amdsmi_link_id_bw_type_t._pack_ = 1 # source:False
struct_amdsmi_link_id_bw_type_t._layout_ = 'ms'
struct_amdsmi_link_id_bw_type_t._fields_ = [
    ('bw_type', amdsmi_io_bw_encoding_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('link_name', ctypes.POINTER(ctypes.c_char)),
]

amdsmi_link_id_bw_type_t = struct_amdsmi_link_id_bw_type_t
class struct_amdsmi_dpm_level_t(Structure):
    pass

struct_amdsmi_dpm_level_t._pack_ = 1 # source:False
struct_amdsmi_dpm_level_t._layout_ = 'ms'
struct_amdsmi_dpm_level_t._fields_ = [
    ('max_dpm_level', ctypes.c_ubyte),
    ('min_dpm_level', ctypes.c_ubyte),
]

amdsmi_dpm_level_t = struct_amdsmi_dpm_level_t
class struct_amdsmi_hsmp_metrics_table_t(Structure):
    pass

struct_amdsmi_hsmp_metrics_table_t._pack_ = 1 # source:True
struct_amdsmi_hsmp_metrics_table_t._layout_ = 'ms'
struct_amdsmi_hsmp_metrics_table_t._fields_ = [
    ('accumulation_counter', ctypes.c_uint32),
    ('max_socket_temperature', ctypes.c_uint32),
    ('max_vr_temperature', ctypes.c_uint32),
    ('max_hbm_temperature', ctypes.c_uint32),
    ('max_socket_temperature_acc', ctypes.c_uint64),
    ('max_vr_temperature_acc', ctypes.c_uint64),
    ('max_hbm_temperature_acc', ctypes.c_uint64),
    ('socket_power_limit', ctypes.c_uint32),
    ('max_socket_power_limit', ctypes.c_uint32),
    ('socket_power', ctypes.c_uint32),
    ('timestamp', ctypes.c_uint64),
    ('socket_energy_acc', ctypes.c_uint64),
    ('ccd_energy_acc', ctypes.c_uint64),
    ('xcd_energy_acc', ctypes.c_uint64),
    ('aid_energy_acc', ctypes.c_uint64),
    ('hbm_energy_acc', ctypes.c_uint64),
    ('cclk_frequency_limit', ctypes.c_uint32),
    ('gfxclk_frequency_limit', ctypes.c_uint32),
    ('fclk_frequency', ctypes.c_uint32),
    ('uclk_frequency', ctypes.c_uint32),
    ('socclk_frequency', ctypes.c_uint32 * 4),
    ('vclk_frequency', ctypes.c_uint32 * 4),
    ('dclk_frequency', ctypes.c_uint32 * 4),
    ('lclk_frequency', ctypes.c_uint32 * 4),
    ('gfxclk_frequency_acc', ctypes.c_uint64 * 8),
    ('cclk_frequency_acc', ctypes.c_uint64 * 96),
    ('max_cclk_frequency', ctypes.c_uint32),
    ('min_cclk_frequency', ctypes.c_uint32),
    ('max_gfxclk_frequency', ctypes.c_uint32),
    ('min_gfxclk_frequency', ctypes.c_uint32),
    ('fclk_frequency_table', ctypes.c_uint32 * 4),
    ('uclk_frequency_table', ctypes.c_uint32 * 4),
    ('socclk_frequency_table', ctypes.c_uint32 * 4),
    ('vclk_frequency_table', ctypes.c_uint32 * 4),
    ('dclk_frequency_table', ctypes.c_uint32 * 4),
    ('lclk_frequency_table', ctypes.c_uint32 * 4),
    ('max_lclk_dpm_range', ctypes.c_uint32),
    ('min_lclk_dpm_range', ctypes.c_uint32),
    ('xgmi_width', ctypes.c_uint32),
    ('xgmi_bitrate', ctypes.c_uint32),
    ('xgmi_read_bandwidth_acc', ctypes.c_uint64 * 8),
    ('xgmi_write_bandwidth_acc', ctypes.c_uint64 * 8),
    ('socket_c0_residency', ctypes.c_uint32),
    ('socket_gfx_busy', ctypes.c_uint32),
    ('dram_bandwidth_utilization', ctypes.c_uint32),
    ('socket_c0_residency_acc', ctypes.c_uint64),
    ('socket_gfx_busy_acc', ctypes.c_uint64),
    ('dram_bandwidth_acc', ctypes.c_uint64),
    ('max_dram_bandwidth', ctypes.c_uint32),
    ('dram_bandwidth_utilization_acc', ctypes.c_uint64),
    ('pcie_bandwidth_acc', ctypes.c_uint64 * 4),
    ('prochot_residency_acc', ctypes.c_uint32),
    ('ppt_residency_acc', ctypes.c_uint32),
    ('socket_thm_residency_acc', ctypes.c_uint32),
    ('vr_thm_residency_acc', ctypes.c_uint32),
    ('hbm_thm_residency_acc', ctypes.c_uint32),
    ('spare', ctypes.c_uint32),
    ('gfxclk_frequency', ctypes.c_uint32 * 8),
]

amdsmi_hsmp_metrics_table_t = struct_amdsmi_hsmp_metrics_table_t
amdsmi_hsmp_freqlimit_src_names = ['cHTC-Active', 'PROCHOT', 'TDC limit', 'PPT Limit', 'OPN Max', 'Reliability Limit', 'APML Agent', 'HSMP Agent'] # Variable ctypes.POINTER(ctypes.c_char) * 8
class struct_amdsmi_cpu_info_t(Structure):
    pass

struct_amdsmi_cpu_info_t._pack_ = 1 # source:False
struct_amdsmi_cpu_info_t._layout_ = 'ms'
struct_amdsmi_cpu_info_t._fields_ = [
    ('model_name', ctypes.c_char * 256),
    ('cpu_family_id', ctypes.c_uint32),
    ('model_id', ctypes.c_uint32),
    ('threads_per_core', ctypes.c_uint32),
    ('cores_per_socket', ctypes.c_uint32),
    ('frequency_boost', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte * 3),
    ('vendor_id', ctypes.c_uint32),
    ('vendor_name', ctypes.c_char * 256),
    ('subvendor_id', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('device_id', ctypes.c_uint64),
    ('rev_id', ctypes.c_uint32),
    ('asic_serial', ctypes.c_char * 256),
    ('socket_id', ctypes.c_uint32),
    ('core_id', ctypes.c_uint32),
    ('num_of_cpu_cores', ctypes.c_uint32),
    ('socket_count', ctypes.c_uint32),
    ('core_count', ctypes.c_uint32),
    ('reserved', ctypes.c_uint32 * 17),
    ('PADDING_2', ctypes.c_ubyte * 4),
]

amdsmi_cpu_info_t = struct_amdsmi_cpu_info_t
class struct_amdsmi_sock_info_t(Structure):
    pass

struct_amdsmi_sock_info_t._pack_ = 1 # source:False
struct_amdsmi_sock_info_t._layout_ = 'ms'
struct_amdsmi_sock_info_t._fields_ = [
    ('socket_id', ctypes.c_uint32),
    ('cores_per_socket', ctypes.c_uint32),
]

amdsmi_sock_info_t = struct_amdsmi_sock_info_t
class struct_amdsmi_nic_stat_t(Structure):
    pass

struct_amdsmi_nic_stat_t._pack_ = 1 # source:False
struct_amdsmi_nic_stat_t._layout_ = 'ms'
struct_amdsmi_nic_stat_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('value', ctypes.c_uint64),
]

amdsmi_nic_stat_t = struct_amdsmi_nic_stat_t

# values for enumeration 'amdsmi_nic_capability_bits_t'
amdsmi_nic_capability_bits_t__enumvalues = {
    1: 'AMDSMI_NIC_CAP_FWCTL',
    2: 'AMDSMI_NIC_CAP_NETDEV',
}
AMDSMI_NIC_CAP_FWCTL = 1
AMDSMI_NIC_CAP_NETDEV = 2
amdsmi_nic_capability_bits_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_nic_type_t'
amdsmi_nic_type_t__enumvalues = {
    0: 'AMDSMI_NIC_TYPE_UNKNOWN',
    1: 'AMDSMI_NIC_TYPE_AINIC',
    2: 'AMDSMI_NIC_TYPE_UALOE',
    3: 'AMDSMI_NIC_TYPE_OTHER',
}
AMDSMI_NIC_TYPE_UNKNOWN = 0
AMDSMI_NIC_TYPE_AINIC = 1
AMDSMI_NIC_TYPE_UALOE = 2
AMDSMI_NIC_TYPE_OTHER = 3
amdsmi_nic_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_nic_asic_info_t(Structure):
    pass

struct_amdsmi_nic_asic_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_asic_info_t._layout_ = 'ms'
struct_amdsmi_nic_asic_info_t._fields_ = [
    ('vendor_id', ctypes.c_uint16),
    ('subvendor_id', ctypes.c_uint16),
    ('device_id', ctypes.c_uint16),
    ('subsystem_id', ctypes.c_uint16),
    ('revision', ctypes.c_ubyte),
    ('permanent_address', ctypes.c_char * 256),
    ('product_name', ctypes.c_char * 256),
    ('part_number', ctypes.c_char * 256),
    ('serial_number', ctypes.c_char * 256),
    ('vendor_name', ctypes.c_char * 256),
    ('PADDING_0', ctypes.c_ubyte),
]

amdsmi_nic_asic_info_t = struct_amdsmi_nic_asic_info_t
class struct_amdsmi_nic_bus_info_t(Structure):
    pass

struct_amdsmi_nic_bus_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_bus_info_t._layout_ = 'ms'
struct_amdsmi_nic_bus_info_t._fields_ = [
    ('bdf', amdsmi_bdf_t),
    ('max_pcie_width', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 3),
    ('max_pcie_speed', ctypes.c_uint32),
    ('pcie_interface_version', ctypes.c_char * 256),
    ('slot_type', ctypes.c_char * 256),
]

amdsmi_nic_bus_info_t = struct_amdsmi_nic_bus_info_t
class struct_amdsmi_nic_numa_info_t(Structure):
    pass

struct_amdsmi_nic_numa_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_numa_info_t._layout_ = 'ms'
struct_amdsmi_nic_numa_info_t._fields_ = [
    ('node', ctypes.c_ubyte),
    ('affinity', ctypes.c_char * 256),
]

amdsmi_nic_numa_info_t = struct_amdsmi_nic_numa_info_t
class struct_amdsmi_nic_fw_entry_t(Structure):
    pass

struct_amdsmi_nic_fw_entry_t._pack_ = 1 # source:False
struct_amdsmi_nic_fw_entry_t._layout_ = 'ms'
struct_amdsmi_nic_fw_entry_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('version', ctypes.c_char * 256),
]

amdsmi_nic_fw_entry_t = struct_amdsmi_nic_fw_entry_t
class struct_amdsmi_nic_fw_info_t(Structure):
    pass

struct_amdsmi_nic_fw_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_fw_info_t._layout_ = 'ms'
struct_amdsmi_nic_fw_info_t._fields_ = [
    ('num_fw', ctypes.c_uint32),
    ('fw', struct_amdsmi_nic_fw_entry_t * 16),
]

amdsmi_nic_fw_info_t = struct_amdsmi_nic_fw_info_t

# values for enumeration 'amdsmi_nic_health_state_t'
amdsmi_nic_health_state_t__enumvalues = {
    0: 'AMDSMI_NIC_HEALTH_UNKNOWN',
    1: 'AMDSMI_NIC_HEALTH_HEALTHY',
    2: 'AMDSMI_NIC_HEALTH_WARNING',
    3: 'AMDSMI_NIC_HEALTH_ERROR',
    4: 'AMDSMI_NIC_HEALTH_UNSUPPORTED',
}
AMDSMI_NIC_HEALTH_UNKNOWN = 0
AMDSMI_NIC_HEALTH_HEALTHY = 1
AMDSMI_NIC_HEALTH_WARNING = 2
AMDSMI_NIC_HEALTH_ERROR = 3
AMDSMI_NIC_HEALTH_UNSUPPORTED = 4
amdsmi_nic_health_state_t = ctypes.c_uint32 # enum
class struct_amdsmi_nic_health_t(Structure):
    pass

struct_amdsmi_nic_health_t._pack_ = 1 # source:False
struct_amdsmi_nic_health_t._layout_ = 'ms'
struct_amdsmi_nic_health_t._fields_ = [
    ('state', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 3),
    ('error_count', ctypes.c_uint32),
    ('reporter', ctypes.c_char * 64),
    ('reserved', ctypes.c_uint64 * 4),
]

amdsmi_nic_health_t = struct_amdsmi_nic_health_t
class struct_amdsmi_nic_port_split_t(Structure):
    pass

struct_amdsmi_nic_port_split_t._pack_ = 1 # source:False
struct_amdsmi_nic_port_split_t._layout_ = 'ms'
struct_amdsmi_nic_port_split_t._fields_ = [
    ('splittable', ctypes.c_ubyte),
    ('split_count', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte * 6),
    ('reserved', ctypes.c_uint64 * 1),
]

amdsmi_nic_port_split_t = struct_amdsmi_nic_port_split_t
class struct_amdsmi_nic_telemetry_t(Structure):
    pass

struct_amdsmi_nic_telemetry_t._pack_ = 1 # source:False
struct_amdsmi_nic_telemetry_t._layout_ = 'ms'
struct_amdsmi_nic_telemetry_t._fields_ = [
    ('health', amdsmi_nic_health_t),
    ('port_split', amdsmi_nic_port_split_t),
    ('reserved', ctypes.c_uint64 * 4),
]

amdsmi_nic_telemetry_t = struct_amdsmi_nic_telemetry_t

# values for enumeration 'amdsmi_metric_unit_t'
amdsmi_metric_unit_t__enumvalues = {
    2: 'AMDSMI_METRIC_UNIT_BOOL',
    5: 'AMDSMI_METRIC_UNIT_MILLIVOLT',
    15: 'AMDSMI_METRIC_UNIT_MILLIDEGREE_CELSIUS',
    16: 'AMDSMI_METRIC_UNIT_MICROWATT',
}
AMDSMI_METRIC_UNIT_BOOL = 2
AMDSMI_METRIC_UNIT_MILLIVOLT = 5
AMDSMI_METRIC_UNIT_MILLIDEGREE_CELSIUS = 15
AMDSMI_METRIC_UNIT_MICROWATT = 16
amdsmi_metric_unit_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_metric_category_t'
amdsmi_metric_category_t__enumvalues = {
    3: 'AMDSMI_METRIC_CATEGORY_TEMPERATURE',
    4: 'AMDSMI_METRIC_CATEGORY_POWER',
    14: 'AMDSMI_METRIC_CATEGORY_VOLTAGE',
}
AMDSMI_METRIC_CATEGORY_TEMPERATURE = 3
AMDSMI_METRIC_CATEGORY_POWER = 4
AMDSMI_METRIC_CATEGORY_VOLTAGE = 14
amdsmi_metric_category_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_nic_sensor_name_t'
amdsmi_nic_sensor_name_t__enumvalues = {
    0: 'AMDSMI_NIC_SENSOR_NAME_UNKNOWN',
    1: 'AMDSMI_NIC_SENSOR_NAME_INPUT',
    2: 'AMDSMI_NIC_SENSOR_NAME_MIN',
    3: 'AMDSMI_NIC_SENSOR_NAME_MAX',
    4: 'AMDSMI_NIC_SENSOR_NAME_LCRIT',
    5: 'AMDSMI_NIC_SENSOR_NAME_CRIT',
    6: 'AMDSMI_NIC_SENSOR_NAME_EMERGENCY',
    7: 'AMDSMI_NIC_SENSOR_NAME_SHUTDOWN',
    8: 'AMDSMI_NIC_SENSOR_NAME_CAP',
    9: 'AMDSMI_NIC_SENSOR_NAME_ALARM_MIN',
    10: 'AMDSMI_NIC_SENSOR_NAME_ALARM_MAX',
    11: 'AMDSMI_NIC_SENSOR_NAME_ALARM_LCRIT',
    12: 'AMDSMI_NIC_SENSOR_NAME_ALARM_CRIT',
    13: 'AMDSMI_NIC_SENSOR_NAME_ALARM_EMERGENCY',
    14: 'AMDSMI_NIC_SENSOR_NAME_ALARM_SHUTDOWN',
    15: 'AMDSMI_NIC_SENSOR_NAME_ALARM_CAP',
}
AMDSMI_NIC_SENSOR_NAME_UNKNOWN = 0
AMDSMI_NIC_SENSOR_NAME_INPUT = 1
AMDSMI_NIC_SENSOR_NAME_MIN = 2
AMDSMI_NIC_SENSOR_NAME_MAX = 3
AMDSMI_NIC_SENSOR_NAME_LCRIT = 4
AMDSMI_NIC_SENSOR_NAME_CRIT = 5
AMDSMI_NIC_SENSOR_NAME_EMERGENCY = 6
AMDSMI_NIC_SENSOR_NAME_SHUTDOWN = 7
AMDSMI_NIC_SENSOR_NAME_CAP = 8
AMDSMI_NIC_SENSOR_NAME_ALARM_MIN = 9
AMDSMI_NIC_SENSOR_NAME_ALARM_MAX = 10
AMDSMI_NIC_SENSOR_NAME_ALARM_LCRIT = 11
AMDSMI_NIC_SENSOR_NAME_ALARM_CRIT = 12
AMDSMI_NIC_SENSOR_NAME_ALARM_EMERGENCY = 13
AMDSMI_NIC_SENSOR_NAME_ALARM_SHUTDOWN = 14
AMDSMI_NIC_SENSOR_NAME_ALARM_CAP = 15
amdsmi_nic_sensor_name_t = ctypes.c_uint32 # enum
class struct_amdsmi_nic_sensor_t(Structure):
    pass

struct_amdsmi_nic_sensor_t._pack_ = 1 # source:False
struct_amdsmi_nic_sensor_t._layout_ = 'ms'
struct_amdsmi_nic_sensor_t._fields_ = [
    ('category', amdsmi_metric_category_t),
    ('name', amdsmi_nic_sensor_name_t),
    ('unit', amdsmi_metric_unit_t),
    ('channel', ctypes.c_uint32),
    ('instance', ctypes.c_uint32),
    ('label', ctypes.c_char * 256),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('value', ctypes.c_int64),
    ('reserved', ctypes.c_uint64 * 4),
]

amdsmi_nic_sensor_t = struct_amdsmi_nic_sensor_t
class struct_amdsmi_nic_port_t(Structure):
    pass

struct_amdsmi_nic_port_t._pack_ = 1 # source:False
struct_amdsmi_nic_port_t._layout_ = 'ms'
struct_amdsmi_nic_port_t._fields_ = [
    ('bdf', amdsmi_bdf_t),
    ('port_num', ctypes.c_uint32),
    ('type', ctypes.c_char * 256),
    ('flavour', ctypes.c_char * 256),
    ('netdev', ctypes.c_char * 256),
    ('ifindex', ctypes.c_ubyte),
    ('mac_address', ctypes.c_char * 256),
    ('carrier', ctypes.c_ubyte),
    ('mtu', ctypes.c_uint16),
    ('link_state', ctypes.c_char * 256),
    ('link_speed', ctypes.c_uint32),
    ('active_fec', ctypes.c_uint32),
    ('autoneg', ctypes.c_char * 256),
    ('pause_autoneg', ctypes.c_char * 256),
    ('pause_rx', ctypes.c_char * 256),
    ('pause_tx', ctypes.c_char * 256),
]

amdsmi_nic_port_t = struct_amdsmi_nic_port_t
class struct_amdsmi_nic_port_info_t(Structure):
    pass

struct_amdsmi_nic_port_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_port_info_t._layout_ = 'ms'
struct_amdsmi_nic_port_info_t._fields_ = [
    ('num_ports', ctypes.c_uint32),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('ports', struct_amdsmi_nic_port_t * 32),
]

amdsmi_nic_port_info_t = struct_amdsmi_nic_port_info_t
class struct_amdsmi_nic_driver_info_t(Structure):
    pass

struct_amdsmi_nic_driver_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_driver_info_t._layout_ = 'ms'
struct_amdsmi_nic_driver_info_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('version', ctypes.c_char * 256),
]

amdsmi_nic_driver_info_t = struct_amdsmi_nic_driver_info_t
class struct_amdsmi_nic_rdma_port_info_t(Structure):
    pass

struct_amdsmi_nic_rdma_port_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_rdma_port_info_t._layout_ = 'ms'
struct_amdsmi_nic_rdma_port_info_t._fields_ = [
    ('netdev', ctypes.c_char * 256),
    ('state', ctypes.c_char * 256),
    ('rdma_port', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte),
    ('max_mtu', ctypes.c_uint16),
    ('active_mtu', ctypes.c_uint16),
]

amdsmi_nic_rdma_port_info_t = struct_amdsmi_nic_rdma_port_info_t
class struct_amdsmi_nic_rdma_dev_info_t(Structure):
    pass

struct_amdsmi_nic_rdma_dev_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_rdma_dev_info_t._layout_ = 'ms'
struct_amdsmi_nic_rdma_dev_info_t._fields_ = [
    ('rdma_dev', ctypes.c_char * 256),
    ('node_guid', ctypes.c_char * 256),
    ('node_type', ctypes.c_char * 256),
    ('sys_image_guid', ctypes.c_char * 256),
    ('fw_ver', ctypes.c_char * 256),
    ('num_rdma_ports', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte),
    ('rdma_port_info', struct_amdsmi_nic_rdma_port_info_t * 32),
]

amdsmi_nic_rdma_dev_info_t = struct_amdsmi_nic_rdma_dev_info_t
class struct_amdsmi_nic_rdma_devices_info_t(Structure):
    pass

struct_amdsmi_nic_rdma_devices_info_t._pack_ = 1 # source:False
struct_amdsmi_nic_rdma_devices_info_t._layout_ = 'ms'
struct_amdsmi_nic_rdma_devices_info_t._fields_ = [
    ('num_rdma_dev', ctypes.c_ubyte),
    ('PADDING_0', ctypes.c_ubyte),
    ('rdma_dev_info', struct_amdsmi_nic_rdma_dev_info_t * 32),
]

amdsmi_nic_rdma_devices_info_t = struct_amdsmi_nic_rdma_devices_info_t
uint64_t = ctypes.c_uint64
try:
    amdsmi_init = _libraries['libamd_smi.so'].amdsmi_init
    amdsmi_init.restype = amdsmi_status_t
    amdsmi_init.argtypes = [uint64_t]
except AttributeError:
    pass
try:
    amdsmi_shut_down = _libraries['libamd_smi.so'].amdsmi_shut_down
    amdsmi_shut_down.restype = amdsmi_status_t
    amdsmi_shut_down.argtypes = []
except AttributeError:
    pass
try:
    amdsmi_get_socket_handles = _libraries['libamd_smi.so'].amdsmi_get_socket_handles
    amdsmi_get_socket_handles.restype = amdsmi_status_t
    amdsmi_get_socket_handles.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
size_t = ctypes.c_uint64
try:
    amdsmi_get_socket_info = _libraries['libamd_smi.so'].amdsmi_get_socket_info
    amdsmi_get_socket_info.restype = amdsmi_status_t
    amdsmi_get_socket_info.argtypes = [amdsmi_socket_handle, size_t, ctypes.POINTER(ctypes.c_char)]
except AttributeError:
    pass
try:
    amdsmi_get_processor_handles = _libraries['libamd_smi.so'].amdsmi_get_processor_handles
    amdsmi_get_processor_handles.restype = amdsmi_status_t
    amdsmi_get_processor_handles.argtypes = [amdsmi_socket_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_node_handle = _libraries['libamd_smi.so'].amdsmi_get_node_handle
    amdsmi_get_node_handle.restype = amdsmi_status_t
    amdsmi_get_node_handle.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_processor_type = _libraries['libamd_smi.so'].amdsmi_get_processor_type
    amdsmi_get_processor_type.restype = amdsmi_status_t
    amdsmi_get_processor_type.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_processor_type_t)]
except AttributeError:
    pass
try:
    amdsmi_get_processor_info = _libraries['libamd_smi.so'].amdsmi_get_processor_info
    amdsmi_get_processor_info.restype = amdsmi_status_t
    amdsmi_get_processor_info.argtypes = [amdsmi_processor_handle, size_t, ctypes.POINTER(ctypes.c_char)]
except AttributeError:
    pass
try:
    amdsmi_get_processor_count_from_handles = _libraries['libamd_smi.so'].amdsmi_get_processor_count_from_handles
    amdsmi_get_processor_count_from_handles.restype = amdsmi_status_t
    amdsmi_get_processor_count_from_handles.argtypes = [ctypes.POINTER(ctypes.POINTER(None)), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_processor_handles_by_type = _libraries['libamd_smi.so'].amdsmi_get_processor_handles_by_type
    amdsmi_get_processor_handles_by_type.restype = amdsmi_status_t
    amdsmi_get_processor_handles_by_type.argtypes = [amdsmi_socket_handle, amdsmi_processor_type_t, ctypes.POINTER(ctypes.POINTER(None)), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_processor_handle_from_bdf = _libraries['libamd_smi.so'].amdsmi_get_processor_handle_from_bdf
    amdsmi_get_processor_handle_from_bdf.restype = amdsmi_status_t
    amdsmi_get_processor_handle_from_bdf.argtypes = [amdsmi_bdf_t, ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_device_bdf = _libraries['libamd_smi.so'].amdsmi_get_gpu_device_bdf
    amdsmi_get_gpu_device_bdf.restype = amdsmi_status_t
    amdsmi_get_gpu_device_bdf.argtypes = [amdsmi_processor_handle, ctypes.POINTER(union_amdsmi_bdf_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_device_uuid = _libraries['libamd_smi.so'].amdsmi_get_gpu_device_uuid
    amdsmi_get_gpu_device_uuid.restype = amdsmi_status_t
    amdsmi_get_gpu_device_uuid.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_char)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_device_cuid = _libraries['libamd_smi.so'].amdsmi_get_gpu_device_cuid
    amdsmi_get_gpu_device_cuid.restype = amdsmi_status_t
    amdsmi_get_gpu_device_cuid.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_char)]
except AttributeError:
    pass

# values for enumeration 'amdsmi_cuid_source_t'
amdsmi_cuid_source_t__enumvalues = {
    0: 'AMDSMI_CUID_SOURCE_UNKNOWN',
    1: 'AMDSMI_CUID_SOURCE_DRIVER',
    3: 'AMDSMI_CUID_SOURCE_LIBRARY',
}
AMDSMI_CUID_SOURCE_UNKNOWN = 0
AMDSMI_CUID_SOURCE_DRIVER = 1
AMDSMI_CUID_SOURCE_LIBRARY = 3
amdsmi_cuid_source_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_cuid_component_type_t'
amdsmi_cuid_component_type_t__enumvalues = {
    0: 'AMDSMI_CUID_COMPONENT_PLATFORM',
    1: 'AMDSMI_CUID_COMPONENT_CPU',
    2: 'AMDSMI_CUID_COMPONENT_GPU',
    3: 'AMDSMI_CUID_COMPONENT_NIC',
    4: 'AMDSMI_CUID_COMPONENT_NPU',
    5: 'AMDSMI_CUID_COMPONENT_STORAGE',
    6: 'AMDSMI_CUID_COMPONENT_MEMORY',
    7: 'AMDSMI_CUID_COMPONENT_GENPCIE',
    8: 'AMDSMI_CUID_COMPONENT_GENC',
    9: 'AMDSMI_CUID_COMPONENT_RACKTRAY',
    10: 'AMDSMI_CUID_COMPONENT_RACK',
    15: 'AMDSMI_CUID_COMPONENT_OTHER',
    255: 'AMDSMI_CUID_COMPONENT_UNKNOWN',
}
AMDSMI_CUID_COMPONENT_PLATFORM = 0
AMDSMI_CUID_COMPONENT_CPU = 1
AMDSMI_CUID_COMPONENT_GPU = 2
AMDSMI_CUID_COMPONENT_NIC = 3
AMDSMI_CUID_COMPONENT_NPU = 4
AMDSMI_CUID_COMPONENT_STORAGE = 5
AMDSMI_CUID_COMPONENT_MEMORY = 6
AMDSMI_CUID_COMPONENT_GENPCIE = 7
AMDSMI_CUID_COMPONENT_GENC = 8
AMDSMI_CUID_COMPONENT_RACKTRAY = 9
AMDSMI_CUID_COMPONENT_RACK = 10
AMDSMI_CUID_COMPONENT_OTHER = 15
AMDSMI_CUID_COMPONENT_UNKNOWN = 255
amdsmi_cuid_component_type_t = ctypes.c_uint32 # enum
class struct_amdsmi_cuid_info_t(Structure):
    pass

struct_amdsmi_cuid_info_t._pack_ = 1 # source:False
struct_amdsmi_cuid_info_t._layout_ = 'ms'
struct_amdsmi_cuid_info_t._fields_ = [
    ('primary', ctypes.c_char * 38),
    ('derived', ctypes.c_char * 38),
    ('component_type', amdsmi_cuid_component_type_t),
    ('source', amdsmi_cuid_source_t),
    ('auxiliary', ctypes.c_ubyte),
    ('reserved_flags', ctypes.c_ubyte * 11),
    ('reserved', ctypes.c_uint64 * 8),
]

amdsmi_cuid_info_t = struct_amdsmi_cuid_info_t
try:
    amdsmi_get_gpu_cuid_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_cuid_info
    amdsmi_get_gpu_cuid_info.restype = amdsmi_status_t
    amdsmi_get_gpu_cuid_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_cuid_info_t)]
except AttributeError:
    pass
class struct_amdsmi_cuid_component_t(Structure):
    pass

struct_amdsmi_cuid_component_t._pack_ = 1 # source:False
struct_amdsmi_cuid_component_t._layout_ = 'ms'
struct_amdsmi_cuid_component_t._fields_ = [
    ('info', amdsmi_cuid_info_t),
    ('bdf', ctypes.c_char * 256),
    ('device_path', ctypes.c_char * 256),
    ('vendor_id', ctypes.c_uint16),
    ('reserved_id', ctypes.c_uint16),
    ('reserved_pad', ctypes.c_uint32),
    ('reserved', ctypes.c_uint64 * 4),
]

amdsmi_cuid_component_t = struct_amdsmi_cuid_component_t
try:
    amdsmi_get_cuid_components = _libraries['libamd_smi.so'].amdsmi_get_cuid_components
    amdsmi_get_cuid_components.restype = amdsmi_status_t
    amdsmi_get_cuid_components.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_cuid_component_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_enumeration_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_enumeration_info
    amdsmi_get_gpu_enumeration_info.restype = amdsmi_status_t
    amdsmi_get_gpu_enumeration_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_enumeration_info_t)]
except AttributeError:
    pass
uint32_t = ctypes.c_uint32
try:
    amdsmi_get_cpu_affinity_with_scope = _libraries['libamd_smi.so'].amdsmi_get_cpu_affinity_with_scope
    amdsmi_get_cpu_affinity_with_scope.restype = amdsmi_status_t
    amdsmi_get_cpu_affinity_with_scope.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint64), amdsmi_affinity_scope_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_virtualization_mode = _libraries['libamd_smi.so'].amdsmi_get_gpu_virtualization_mode
    amdsmi_get_gpu_virtualization_mode.restype = amdsmi_status_t
    amdsmi_get_gpu_virtualization_mode.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_virtualization_mode_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_processor_handles = _libraries['libamd_smi.so'].amdsmi_get_nic_processor_handles
    amdsmi_get_nic_processor_handles.restype = amdsmi_status_t
    amdsmi_get_nic_processor_handles.argtypes = [amdsmi_socket_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_nic_device_bdf = _libraries['libamd_smi.so'].amdsmi_get_nic_device_bdf
    amdsmi_get_nic_device_bdf.restype = amdsmi_status_t
    amdsmi_get_nic_device_bdf.argtypes = [amdsmi_processor_handle, ctypes.POINTER(union_amdsmi_bdf_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_id = _libraries['libamd_smi.so'].amdsmi_get_gpu_id
    amdsmi_get_gpu_id.restype = amdsmi_status_t
    amdsmi_get_gpu_id.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_revision = _libraries['libamd_smi.so'].amdsmi_get_gpu_revision
    amdsmi_get_gpu_revision.restype = amdsmi_status_t
    amdsmi_get_gpu_revision.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_vendor_name = _libraries['libamd_smi.so'].amdsmi_get_gpu_vendor_name
    amdsmi_get_gpu_vendor_name.restype = amdsmi_status_t
    amdsmi_get_gpu_vendor_name.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), size_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_vram_vendor = _libraries['libamd_smi.so'].amdsmi_get_gpu_vram_vendor
    amdsmi_get_gpu_vram_vendor.restype = amdsmi_status_t
    amdsmi_get_gpu_vram_vendor.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_subsystem_id = _libraries['libamd_smi.so'].amdsmi_get_gpu_subsystem_id
    amdsmi_get_gpu_subsystem_id.restype = amdsmi_status_t
    amdsmi_get_gpu_subsystem_id.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_subsystem_name = _libraries['libamd_smi.so'].amdsmi_get_gpu_subsystem_name
    amdsmi_get_gpu_subsystem_name.restype = amdsmi_status_t
    amdsmi_get_gpu_subsystem_name.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), size_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_pci_bandwidth = _libraries['libamd_smi.so'].amdsmi_get_gpu_pci_bandwidth
    amdsmi_get_gpu_pci_bandwidth.restype = amdsmi_status_t
    amdsmi_get_gpu_pci_bandwidth.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_pcie_bandwidth_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_bdf_id = _libraries['libamd_smi.so'].amdsmi_get_gpu_bdf_id
    amdsmi_get_gpu_bdf_id.restype = amdsmi_status_t
    amdsmi_get_gpu_bdf_id.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_topo_numa_affinity = _libraries['libamd_smi.so'].amdsmi_get_gpu_topo_numa_affinity
    amdsmi_get_gpu_topo_numa_affinity.restype = amdsmi_status_t
    amdsmi_get_gpu_topo_numa_affinity.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_int32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_pci_throughput = _libraries['libamd_smi.so'].amdsmi_get_gpu_pci_throughput
    amdsmi_get_gpu_pci_throughput.restype = amdsmi_status_t
    amdsmi_get_gpu_pci_throughput.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_pci_replay_counter = _libraries['libamd_smi.so'].amdsmi_get_gpu_pci_replay_counter
    amdsmi_get_gpu_pci_replay_counter.restype = amdsmi_status_t
    amdsmi_get_gpu_pci_replay_counter.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_pci_bandwidth = _libraries['libamd_smi.so'].amdsmi_set_gpu_pci_bandwidth
    amdsmi_set_gpu_pci_bandwidth.restype = amdsmi_status_t
    amdsmi_set_gpu_pci_bandwidth.argtypes = [amdsmi_processor_handle, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_energy_count = _libraries['libamd_smi.so'].amdsmi_get_energy_count
    amdsmi_get_energy_count.restype = amdsmi_status_t
    amdsmi_get_energy_count.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_set_power_cap = _libraries['libamd_smi.so'].amdsmi_set_power_cap
    amdsmi_set_power_cap.restype = amdsmi_status_t
    amdsmi_set_power_cap.argtypes = [amdsmi_processor_handle, uint32_t, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_power_profile = _libraries['libamd_smi.so'].amdsmi_set_gpu_power_profile
    amdsmi_set_gpu_power_profile.restype = amdsmi_status_t
    amdsmi_set_gpu_power_profile.argtypes = [amdsmi_processor_handle, uint32_t, amdsmi_power_profile_preset_masks_t]
except AttributeError:
    pass
try:
    amdsmi_get_supported_power_cap = _libraries['libamd_smi.so'].amdsmi_get_supported_power_cap
    amdsmi_get_supported_power_cap.restype = amdsmi_status_t
    amdsmi_get_supported_power_cap.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(amdsmi_power_cap_type_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_power = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_power
    amdsmi_get_cpu_socket_power.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_power.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_power_cap = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_power_cap
    amdsmi_get_cpu_socket_power_cap.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_power_cap.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_power_cap_max = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_power_cap_max
    amdsmi_get_cpu_socket_power_cap_max.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_power_cap_max.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_pwr_svi_telemetry_all_rails = _libraries['libamd_smi.so'].amdsmi_get_cpu_pwr_svi_telemetry_all_rails
    amdsmi_get_cpu_pwr_svi_telemetry_all_rails.restype = amdsmi_status_t
    amdsmi_get_cpu_pwr_svi_telemetry_all_rails.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_socket_power_cap = _libraries['libamd_smi.so'].amdsmi_set_cpu_socket_power_cap
    amdsmi_set_cpu_socket_power_cap.restype = amdsmi_status_t
    amdsmi_set_cpu_socket_power_cap.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
uint8_t = ctypes.c_uint8
try:
    amdsmi_set_cpu_pwr_efficiency_mode = _libraries['libamd_smi.so'].amdsmi_set_cpu_pwr_efficiency_mode
    amdsmi_set_cpu_pwr_efficiency_mode.restype = amdsmi_status_t
    amdsmi_set_cpu_pwr_efficiency_mode.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_pwr_efficiency_mode = _libraries['libamd_smi.so'].amdsmi_get_cpu_pwr_efficiency_mode
    amdsmi_get_cpu_pwr_efficiency_mode.restype = amdsmi_status_t
    amdsmi_get_cpu_pwr_efficiency_mode.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_ccd_power = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_ccd_power
    amdsmi_get_cpu_core_ccd_power.restype = amdsmi_status_t
    amdsmi_get_cpu_core_ccd_power.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_memory_total = _libraries['libamd_smi.so'].amdsmi_get_gpu_memory_total
    amdsmi_get_gpu_memory_total.restype = amdsmi_status_t
    amdsmi_get_gpu_memory_total.argtypes = [amdsmi_processor_handle, amdsmi_memory_type_t, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_memory_usage = _libraries['libamd_smi.so'].amdsmi_get_gpu_memory_usage
    amdsmi_get_gpu_memory_usage.restype = amdsmi_status_t
    amdsmi_get_gpu_memory_usage.argtypes = [amdsmi_processor_handle, amdsmi_memory_type_t, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_bad_page_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_bad_page_info
    amdsmi_get_gpu_bad_page_info.restype = amdsmi_status_t
    amdsmi_get_gpu_bad_page_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_retired_page_record_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_bad_page_threshold = _libraries['libamd_smi.so'].amdsmi_get_gpu_bad_page_threshold
    amdsmi_get_gpu_bad_page_threshold.restype = amdsmi_status_t
    amdsmi_get_gpu_bad_page_threshold.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_gpu_validate_ras_eeprom = _libraries['libamd_smi.so'].amdsmi_gpu_validate_ras_eeprom
    amdsmi_gpu_validate_ras_eeprom.restype = amdsmi_status_t
    amdsmi_gpu_validate_ras_eeprom.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ras_block_features_enabled = _libraries['libamd_smi.so'].amdsmi_get_gpu_ras_block_features_enabled
    amdsmi_get_gpu_ras_block_features_enabled.restype = amdsmi_status_t
    amdsmi_get_gpu_ras_block_features_enabled.argtypes = [amdsmi_processor_handle, amdsmi_gpu_block_t, ctypes.POINTER(amdsmi_ras_err_state_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_memory_reserved_pages = _libraries['libamd_smi.so'].amdsmi_get_gpu_memory_reserved_pages
    amdsmi_get_gpu_memory_reserved_pages.restype = amdsmi_status_t
    amdsmi_get_gpu_memory_reserved_pages.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_retired_page_record_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_fan_rpms = _libraries['libamd_smi.so'].amdsmi_get_gpu_fan_rpms
    amdsmi_get_gpu_fan_rpms.restype = amdsmi_status_t
    amdsmi_get_gpu_fan_rpms.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_int64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_fan_speed = _libraries['libamd_smi.so'].amdsmi_get_gpu_fan_speed
    amdsmi_get_gpu_fan_speed.restype = amdsmi_status_t
    amdsmi_get_gpu_fan_speed.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_int64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_fan_speed_max = _libraries['libamd_smi.so'].amdsmi_get_gpu_fan_speed_max
    amdsmi_get_gpu_fan_speed_max.restype = amdsmi_status_t
    amdsmi_get_gpu_fan_speed_max.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_cache_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_cache_info
    amdsmi_get_gpu_cache_info.restype = amdsmi_status_t
    amdsmi_get_gpu_cache_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_gpu_cache_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_volt_metric = _libraries['libamd_smi.so'].amdsmi_get_gpu_volt_metric
    amdsmi_get_gpu_volt_metric.restype = amdsmi_status_t
    amdsmi_get_gpu_volt_metric.argtypes = [amdsmi_processor_handle, amdsmi_voltage_type_t, amdsmi_voltage_metric_t, ctypes.POINTER(ctypes.c_int64)]
except AttributeError:
    pass
try:
    amdsmi_reset_gpu_fan = _libraries['libamd_smi.so'].amdsmi_reset_gpu_fan
    amdsmi_reset_gpu_fan.restype = amdsmi_status_t
    amdsmi_reset_gpu_fan.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_fan_speed = _libraries['libamd_smi.so'].amdsmi_set_gpu_fan_speed
    amdsmi_set_gpu_fan_speed.restype = amdsmi_status_t
    amdsmi_set_gpu_fan_speed.argtypes = [amdsmi_processor_handle, uint32_t, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_busy_percent = _libraries['libamd_smi.so'].amdsmi_get_gpu_busy_percent
    amdsmi_get_gpu_busy_percent.restype = amdsmi_status_t
    amdsmi_get_gpu_busy_percent.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_vcn_busy_percent = _libraries['libamd_smi.so'].amdsmi_get_vcn_busy_percent
    amdsmi_get_vcn_busy_percent.restype = amdsmi_status_t
    amdsmi_get_vcn_busy_percent.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_utilization_count = _libraries['libamd_smi.so'].amdsmi_get_utilization_count
    amdsmi_get_utilization_count.restype = amdsmi_status_t
    amdsmi_get_utilization_count.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_utilization_counter_t), uint32_t, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_perf_level = _libraries['libamd_smi.so'].amdsmi_get_gpu_perf_level
    amdsmi_get_gpu_perf_level.restype = amdsmi_status_t
    amdsmi_get_gpu_perf_level.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_dev_perf_level_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_perf_determinism_mode = _libraries['libamd_smi.so'].amdsmi_set_gpu_perf_determinism_mode
    amdsmi_set_gpu_perf_determinism_mode.restype = amdsmi_status_t
    amdsmi_set_gpu_perf_determinism_mode.argtypes = [amdsmi_processor_handle, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_overdrive_level = _libraries['libamd_smi.so'].amdsmi_get_gpu_overdrive_level
    amdsmi_get_gpu_overdrive_level.restype = amdsmi_status_t
    amdsmi_get_gpu_overdrive_level.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_mem_overdrive_level = _libraries['libamd_smi.so'].amdsmi_get_gpu_mem_overdrive_level
    amdsmi_get_gpu_mem_overdrive_level.restype = amdsmi_status_t
    amdsmi_get_gpu_mem_overdrive_level.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_clk_freq = _libraries['libamd_smi.so'].amdsmi_get_clk_freq
    amdsmi_get_clk_freq.restype = amdsmi_status_t
    amdsmi_get_clk_freq.argtypes = [amdsmi_processor_handle, amdsmi_clk_type_t, ctypes.POINTER(struct_amdsmi_frequencies_t)]
except AttributeError:
    pass
try:
    amdsmi_reset_gpu = _libraries['libamd_smi.so'].amdsmi_reset_gpu
    amdsmi_reset_gpu.restype = amdsmi_status_t
    amdsmi_reset_gpu.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_od_volt_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_od_volt_info
    amdsmi_get_gpu_od_volt_info.restype = amdsmi_status_t
    amdsmi_get_gpu_od_volt_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_od_volt_freq_data_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_metrics_header_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_metrics_header_info
    amdsmi_get_gpu_metrics_header_info.restype = amdsmi_status_t
    amdsmi_get_gpu_metrics_header_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amd_metrics_table_header_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_metrics_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_metrics_info
    amdsmi_get_gpu_metrics_info.restype = amdsmi_status_t
    amdsmi_get_gpu_metrics_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_gpu_metrics_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_partition_metrics_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_partition_metrics_info
    amdsmi_get_gpu_partition_metrics_info.restype = amdsmi_status_t
    amdsmi_get_gpu_partition_metrics_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_gpu_metrics_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_pm_metrics_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_pm_metrics_info
    amdsmi_get_gpu_pm_metrics_info.restype = amdsmi_status_t
    amdsmi_get_gpu_pm_metrics_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.POINTER(struct_amdsmi_name_value_t)), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_reg_table_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_reg_table_info
    amdsmi_get_gpu_reg_table_info.restype = amdsmi_status_t
    amdsmi_get_gpu_reg_table_info.argtypes = [amdsmi_processor_handle, amdsmi_reg_type_t, ctypes.POINTER(ctypes.POINTER(struct_amdsmi_name_value_t)), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_clk_limit = _libraries['libamd_smi.so'].amdsmi_set_gpu_clk_limit
    amdsmi_set_gpu_clk_limit.restype = amdsmi_status_t
    amdsmi_set_gpu_clk_limit.argtypes = [amdsmi_processor_handle, amdsmi_clk_type_t, amdsmi_clk_limit_type_t, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_od_clk_info = _libraries['libamd_smi.so'].amdsmi_set_gpu_od_clk_info
    amdsmi_set_gpu_od_clk_info.restype = amdsmi_status_t
    amdsmi_set_gpu_od_clk_info.argtypes = [amdsmi_processor_handle, amdsmi_freq_ind_t, uint64_t, amdsmi_clk_type_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_od_volt_info = _libraries['libamd_smi.so'].amdsmi_set_gpu_od_volt_info
    amdsmi_set_gpu_od_volt_info.restype = amdsmi_status_t
    amdsmi_set_gpu_od_volt_info.argtypes = [amdsmi_processor_handle, uint32_t, uint64_t, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_od_volt_curve_regions = _libraries['libamd_smi.so'].amdsmi_get_gpu_od_volt_curve_regions
    amdsmi_get_gpu_od_volt_curve_regions.restype = amdsmi_status_t
    amdsmi_get_gpu_od_volt_curve_regions.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_freq_volt_region_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_power_profile_presets = _libraries['libamd_smi.so'].amdsmi_get_gpu_power_profile_presets
    amdsmi_get_gpu_power_profile_presets.restype = amdsmi_status_t
    amdsmi_get_gpu_power_profile_presets.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(struct_amdsmi_power_profile_status_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_perf_level = _libraries['libamd_smi.so'].amdsmi_set_gpu_perf_level
    amdsmi_set_gpu_perf_level.restype = amdsmi_status_t
    amdsmi_set_gpu_perf_level.argtypes = [amdsmi_processor_handle, amdsmi_dev_perf_level_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_overdrive_level = _libraries['libamd_smi.so'].amdsmi_set_gpu_overdrive_level
    amdsmi_set_gpu_overdrive_level.restype = amdsmi_status_t
    amdsmi_set_gpu_overdrive_level.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_clk_freq = _libraries['libamd_smi.so'].amdsmi_set_clk_freq
    amdsmi_set_clk_freq.restype = amdsmi_status_t
    amdsmi_set_clk_freq.argtypes = [amdsmi_processor_handle, amdsmi_clk_type_t, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_soc_pstate = _libraries['libamd_smi.so'].amdsmi_get_soc_pstate
    amdsmi_get_soc_pstate.restype = amdsmi_status_t
    amdsmi_get_soc_pstate.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_dpm_policy_t)]
except AttributeError:
    pass
try:
    amdsmi_set_soc_pstate = _libraries['libamd_smi.so'].amdsmi_set_soc_pstate
    amdsmi_set_soc_pstate.restype = amdsmi_status_t
    amdsmi_set_soc_pstate.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_xgmi_plpd = _libraries['libamd_smi.so'].amdsmi_get_xgmi_plpd
    amdsmi_get_xgmi_plpd.restype = amdsmi_status_t
    amdsmi_get_xgmi_plpd.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_dpm_policy_t)]
except AttributeError:
    pass
try:
    amdsmi_set_xgmi_plpd = _libraries['libamd_smi.so'].amdsmi_set_xgmi_plpd
    amdsmi_set_xgmi_plpd.restype = amdsmi_status_t
    amdsmi_set_xgmi_plpd.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_process_isolation = _libraries['libamd_smi.so'].amdsmi_get_gpu_process_isolation
    amdsmi_get_gpu_process_isolation.restype = amdsmi_status_t
    amdsmi_get_gpu_process_isolation.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_process_isolation = _libraries['libamd_smi.so'].amdsmi_set_gpu_process_isolation
    amdsmi_set_gpu_process_isolation.restype = amdsmi_status_t
    amdsmi_set_gpu_process_isolation.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_clean_gpu_local_data = _libraries['libamd_smi.so'].amdsmi_clean_gpu_local_data
    amdsmi_clean_gpu_local_data.restype = amdsmi_status_t
    amdsmi_clean_gpu_local_data.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass

# values for enumeration 'amdsmi_fabric_telemetry_category_t'
amdsmi_fabric_telemetry_category_t__enumvalues = {
    0: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_UALOE',
    1: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_SWITCH',
    2: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_CRYPTO',
    3: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_PFC',
    4: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_NETPORT',
    5: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_UALOE',
    6: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_NETPORT',
    7: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX',
    4294967295: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_INVALID',
    4294967295: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_UNKNOWN',
}
AMDSMI_FABRIC_TELEMETRY_CATEGORY_UALOE = 0
AMDSMI_FABRIC_TELEMETRY_CATEGORY_SWITCH = 1
AMDSMI_FABRIC_TELEMETRY_CATEGORY_CRYPTO = 2
AMDSMI_FABRIC_TELEMETRY_CATEGORY_PFC = 3
AMDSMI_FABRIC_TELEMETRY_CATEGORY_NETPORT = 4
AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_UALOE = 5
AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_NETPORT = 6
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX = 7
AMDSMI_FABRIC_TELEMETRY_CATEGORY_INVALID = 4294967295
AMDSMI_FABRIC_TELEMETRY_CATEGORY_UNKNOWN = 4294967295
amdsmi_fabric_telemetry_category_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_fabric_telemetry_category_mask_t'
amdsmi_fabric_telemetry_category_mask_t__enumvalues = {
    1: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_UALOE',
    2: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_SWITCH',
    4: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_CRYPTO',
    8: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_PFC',
    16: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_NETPORT',
    32: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_UALOE',
    64: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_NETPORT',
    127: 'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_ALL_KNOWN',
}
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_UALOE = 1
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_SWITCH = 2
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_CRYPTO = 4
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_PFC = 8
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_NETPORT = 16
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_UALOE = 32
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_NETPORT = 64
AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_ALL_KNOWN = 127
amdsmi_fabric_telemetry_category_mask_t = ctypes.c_uint32 # enum
class struct_amdsmi_fabric_telemetry_item_t(Structure):
    pass

struct_amdsmi_fabric_telemetry_item_t._pack_ = 1 # source:False
struct_amdsmi_fabric_telemetry_item_t._layout_ = 'ms'
struct_amdsmi_fabric_telemetry_item_t._fields_ = [
    ('id', ctypes.c_uint64),
    ('value', ctypes.c_uint64),
]

amdsmi_fabric_telemetry_item_t = struct_amdsmi_fabric_telemetry_item_t
class struct_amdsmi_fabric_label_t(Structure):
    pass

struct_amdsmi_fabric_label_t._pack_ = 1 # source:False
struct_amdsmi_fabric_label_t._layout_ = 'ms'
struct_amdsmi_fabric_label_t._fields_ = [
    ('text', ctypes.c_char * 32),
]

amdsmi_fabric_label_t = struct_amdsmi_fabric_label_t
class struct_amdsmi_fabric_telemetry_instance_t(Structure):
    pass

struct_amdsmi_fabric_telemetry_instance_t._pack_ = 1 # source:False
struct_amdsmi_fabric_telemetry_instance_t._layout_ = 'ms'
struct_amdsmi_fabric_telemetry_instance_t._fields_ = [
    ('name', amdsmi_fabric_label_t),
    ('logical_idx', ctypes.c_uint32),
    ('item_count', ctypes.c_uint32),
    ('items', ctypes.POINTER(struct_amdsmi_fabric_telemetry_item_t)),
]

amdsmi_fabric_telemetry_instance_t = struct_amdsmi_fabric_telemetry_instance_t
class struct_amdsmi_fabric_telemetry_dataset_t(Structure):
    pass

class struct_timespec(Structure):
    pass

struct_timespec._pack_ = 1 # source:False
struct_timespec._layout_ = 'ms'
struct_timespec._fields_ = [
    ('tv_sec', ctypes.c_int64),
    ('tv_nsec', ctypes.c_int64),
]

struct_amdsmi_fabric_telemetry_dataset_t._pack_ = 1 # source:False
struct_amdsmi_fabric_telemetry_dataset_t._layout_ = 'ms'
struct_amdsmi_fabric_telemetry_dataset_t._fields_ = [
    ('category', amdsmi_fabric_telemetry_category_t),
    ('PADDING_0', ctypes.c_ubyte * 4),
    ('generation_count', ctypes.c_uint64),
    ('timestamp', struct_timespec),
    ('instance_count', ctypes.c_uint32),
    ('PADDING_1', ctypes.c_ubyte * 4),
    ('instances', ctypes.POINTER(struct_amdsmi_fabric_telemetry_instance_t)),
]

amdsmi_fabric_telemetry_dataset_t = struct_amdsmi_fabric_telemetry_dataset_t
class struct_amdsmi_fabric_telemetry_t(Structure):
    pass

struct_amdsmi_fabric_telemetry_t._pack_ = 1 # source:False
struct_amdsmi_fabric_telemetry_t._layout_ = 'ms'
struct_amdsmi_fabric_telemetry_t._fields_ = [
    ('datasets', ctypes.POINTER(struct_amdsmi_fabric_telemetry_dataset_t) * 7),
]

amdsmi_fabric_telemetry_t = struct_amdsmi_fabric_telemetry_t
try:
    amdsmi_alloc_fabric_telemetry = _libraries['libamd_smi.so'].amdsmi_alloc_fabric_telemetry
    amdsmi_alloc_fabric_telemetry.restype = amdsmi_status_t
    amdsmi_alloc_fabric_telemetry.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.POINTER(struct_amdsmi_fabric_telemetry_t))]
except AttributeError:
    pass
try:
    amdsmi_get_fabric_telemetry_data = _libraries['libamd_smi.so'].amdsmi_get_fabric_telemetry_data
    amdsmi_get_fabric_telemetry_data.restype = amdsmi_status_t
    amdsmi_get_fabric_telemetry_data.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_fabric_telemetry_t)]
except AttributeError:
    pass
try:
    amdsmi_fabric_telem_id_to_string = _libraries['libamd_smi.so'].amdsmi_fabric_telem_id_to_string
    amdsmi_fabric_telem_id_to_string.restype = amdsmi_status_t
    amdsmi_fabric_telem_id_to_string.argtypes = [uint64_t, ctypes.POINTER(ctypes.POINTER(ctypes.c_char))]
except AttributeError:
    pass
try:
    amdsmi_free_fabric_telemetry = _libraries['libamd_smi.so'].amdsmi_free_fabric_telemetry
    amdsmi_free_fabric_telemetry.restype = amdsmi_status_t
    amdsmi_free_fabric_telemetry.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_fabric_telemetry_t)]
except AttributeError:
    pass

# values for enumeration 'amdsmi_fabric_size_constants_t'
amdsmi_fabric_size_constants_t__enumvalues = {
    32: 'AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE',
    16: 'AMDSMI_FABRIC_MAX_LOCAL_GPUS',
}
AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE = 32
AMDSMI_FABRIC_MAX_LOCAL_GPUS = 16
amdsmi_fabric_size_constants_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_fabric_type_t'
amdsmi_fabric_type_t__enumvalues = {
    0: 'AMDSMI_FABRIC_TYPE_UALOE',
    1: 'AMDSMI_FABRIC_TYPE_UALINK',
    2: 'AMDSMI_FABRIC_TYPE_UNKNOWN',
    1: 'AMDSMI_FABRIC_TYPE_UALLINK',
}
AMDSMI_FABRIC_TYPE_UALOE = 0
AMDSMI_FABRIC_TYPE_UALINK = 1
AMDSMI_FABRIC_TYPE_UNKNOWN = 2
AMDSMI_FABRIC_TYPE_UALLINK = 1
amdsmi_fabric_type_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_fabric_npa_address_mode_t'
amdsmi_fabric_npa_address_mode_t__enumvalues = {
    0: 'AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_ALIASING',
    1: 'AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_IDENTIFICATION',
    2: 'AMDSMI_FABRIC_NPA_ADDRESS_MODE_UNKNOWN',
}
AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_ALIASING = 0
AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_IDENTIFICATION = 1
AMDSMI_FABRIC_NPA_ADDRESS_MODE_UNKNOWN = 2
amdsmi_fabric_npa_address_mode_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_fabric_accelerator_vpod_state_t'
amdsmi_fabric_accelerator_vpod_state_t__enumvalues = {
    0: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED',
    1: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED',
    2: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY',
    3: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE',
    4: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR',
    5: 'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNKNOWN',
}
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED = 0
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED = 1
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY = 2
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE = 3
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR = 4
AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNKNOWN = 5
amdsmi_fabric_accelerator_vpod_state_t = ctypes.c_uint32 # enum
class struct_amdsmi_fabric_info_v1_t(Structure):
    pass

struct_amdsmi_fabric_info_v1_t._pack_ = 1 # source:False
struct_amdsmi_fabric_info_v1_t._layout_ = 'ms'
struct_amdsmi_fabric_info_v1_t._fields_ = [
    ('accelerator_id', ctypes.c_uint32),
    ('fabric_type', amdsmi_fabric_type_t),
    ('bandwidth', ctypes.c_uint32),
    ('latency', ctypes.c_uint32),
    ('ppod_id', ctypes.c_ubyte * 16),
    ('ppod_size', ctypes.c_uint32),
    ('vpod_id', ctypes.c_uint32),
    ('vpod_size', ctypes.c_uint32),
    ('vpod_active_accelerators', ctypes.c_uint32 * 32),
    ('local_accelerators', ctypes.c_uint32 * 16),
    ('addr_mode', amdsmi_fabric_npa_address_mode_t),
    ('accel_state', amdsmi_fabric_accelerator_vpod_state_t),
]

amdsmi_fabric_info_v1_t = struct_amdsmi_fabric_info_v1_t
class struct_amdsmi_fabric_info_t(Structure):
    pass

class union_fabric_info_(Union):
    _pack_ = 1 # source:False
    _layout_ = 'ms'
    _fields_ = [
    ('v1', amdsmi_fabric_info_v1_t),
     ]

struct_amdsmi_fabric_info_t._pack_ = 1 # source:False
struct_amdsmi_fabric_info_t._layout_ = 'ms'
struct_amdsmi_fabric_info_t._fields_ = [
    ('bdf', amdsmi_bdf_t),
    ('fabric_version', ctypes.c_uint32),
    ('fabric_info', union_fabric_info_),
    ('reserved', ctypes.c_uint32 * 15),
    ('PADDING_0', ctypes.c_ubyte * 4),
]

amdsmi_fabric_info_t = struct_amdsmi_fabric_info_t
try:
    amdsmi_get_gpu_fabric_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_fabric_info
    amdsmi_get_gpu_fabric_info.restype = amdsmi_status_t
    amdsmi_get_gpu_fabric_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_fabric_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_lib_version = _libraries['libamd_smi.so'].amdsmi_get_lib_version
    amdsmi_get_lib_version.restype = amdsmi_status_t
    amdsmi_get_lib_version.argtypes = [ctypes.POINTER(struct_amdsmi_version_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ecc_count = _libraries['libamd_smi.so'].amdsmi_get_gpu_ecc_count
    amdsmi_get_gpu_ecc_count.restype = amdsmi_status_t
    amdsmi_get_gpu_ecc_count.argtypes = [amdsmi_processor_handle, amdsmi_gpu_block_t, ctypes.POINTER(struct_amdsmi_error_count_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ecc_enabled = _libraries['libamd_smi.so'].amdsmi_get_gpu_ecc_enabled
    amdsmi_get_gpu_ecc_enabled.restype = amdsmi_status_t
    amdsmi_get_gpu_ecc_enabled.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_total_ecc_count = _libraries['libamd_smi.so'].amdsmi_get_gpu_total_ecc_count
    amdsmi_get_gpu_total_ecc_count.restype = amdsmi_status_t
    amdsmi_get_gpu_total_ecc_count.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_error_count_t)]
except AttributeError:
    pass
class struct_amdsmi_cper_guid_t(Structure):
    pass

struct_amdsmi_cper_guid_t._pack_ = 1 # source:False
struct_amdsmi_cper_guid_t._layout_ = 'ms'
struct_amdsmi_cper_guid_t._fields_ = [
    ('b', ctypes.c_ubyte * 16),
]

amdsmi_cper_guid_t = struct_amdsmi_cper_guid_t
class struct_amdsmi_cper_timestamp_t(Structure):
    pass

struct_amdsmi_cper_timestamp_t._pack_ = 1 # source:False
struct_amdsmi_cper_timestamp_t._layout_ = 'ms'
struct_amdsmi_cper_timestamp_t._fields_ = [
    ('seconds', ctypes.c_ubyte),
    ('minutes', ctypes.c_ubyte),
    ('hours', ctypes.c_ubyte),
    ('flag', ctypes.c_ubyte),
    ('day', ctypes.c_ubyte),
    ('month', ctypes.c_ubyte),
    ('year', ctypes.c_ubyte),
    ('century', ctypes.c_ubyte),
]

amdsmi_cper_timestamp_t = struct_amdsmi_cper_timestamp_t
class union_amdsmi_cper_valid_bits_t(Union):
    pass

class struct_valid_bits_(Structure):
    pass

struct_valid_bits_._pack_ = 1 # source:False
struct_valid_bits_._layout_ = 'ms'
struct_valid_bits_._fields_ = [
    ('platform_id', ctypes.c_uint32, 1),
    ('timestamp', ctypes.c_uint32, 1),
    ('partition_id', ctypes.c_uint32, 1),
    ('reserved', ctypes.c_uint32, 29),
]

union_amdsmi_cper_valid_bits_t._pack_ = 1 # source:False
union_amdsmi_cper_valid_bits_t._layout_ = 'ms'
union_amdsmi_cper_valid_bits_t._fields_ = [
    ('valid_bits', struct_valid_bits_),
    ('valid_mask', ctypes.c_uint32),
]

amdsmi_cper_valid_bits_t = union_amdsmi_cper_valid_bits_t
class struct_amdsmi_cper_hdr_t(Structure):
    pass

struct_amdsmi_cper_hdr_t._pack_ = 1 # source:False
struct_amdsmi_cper_hdr_t._layout_ = 'ms'
struct_amdsmi_cper_hdr_t._fields_ = [
    ('signature', ctypes.c_char * 4),
    ('revision', ctypes.c_uint16),
    ('signature_end', ctypes.c_uint32),
    ('sec_cnt', ctypes.c_uint16),
    ('error_severity', amdsmi_cper_sev_t),
    ('cper_valid_bits', amdsmi_cper_valid_bits_t),
    ('record_length', ctypes.c_uint32),
    ('timestamp', amdsmi_cper_timestamp_t),
    ('platform_id', ctypes.c_char * 16),
    ('partition_id', amdsmi_cper_guid_t),
    ('creator_id', ctypes.c_char * 16),
    ('notify_type', amdsmi_cper_guid_t),
    ('record_id', ctypes.c_char * 8),
    ('flags', ctypes.c_uint32),
    ('persistence_info', ctypes.c_uint64),
    ('reserved', ctypes.c_ubyte * 12),
]

amdsmi_cper_hdr_t = struct_amdsmi_cper_hdr_t
try:
    amdsmi_get_afids_from_cper = _libraries['libamd_smi.so'].amdsmi_get_afids_from_cper
    amdsmi_get_afids_from_cper.restype = amdsmi_status_t
    amdsmi_get_afids_from_cper.argtypes = [ctypes.POINTER(ctypes.c_char), uint32_t, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ras_feature_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_ras_feature_info
    amdsmi_get_gpu_ras_feature_info.restype = amdsmi_status_t
    amdsmi_get_gpu_ras_feature_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_ras_feature_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_cper_entries = _libraries['libamd_smi.so'].amdsmi_get_gpu_cper_entries
    amdsmi_get_gpu_cper_entries.restype = amdsmi_status_t
    amdsmi_get_gpu_cper_entries.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.POINTER(struct_amdsmi_cper_hdr_t)), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_fabric_cper_entries = _libraries['libamd_smi.so'].amdsmi_get_fabric_cper_entries
    amdsmi_get_fabric_cper_entries.restype = amdsmi_status_t
    amdsmi_get_fabric_cper_entries.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.POINTER(struct_amdsmi_cper_hdr_t)), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ecc_status = _libraries['libamd_smi.so'].amdsmi_get_gpu_ecc_status
    amdsmi_get_gpu_ecc_status.restype = amdsmi_status_t
    amdsmi_get_gpu_ecc_status.argtypes = [amdsmi_processor_handle, amdsmi_gpu_block_t, ctypes.POINTER(amdsmi_ras_err_state_t)]
except AttributeError:
    pass
try:
    amdsmi_status_code_to_string = _libraries['libamd_smi.so'].amdsmi_status_code_to_string
    amdsmi_status_code_to_string.restype = amdsmi_status_t
    amdsmi_status_code_to_string.argtypes = [amdsmi_status_t, ctypes.POINTER(ctypes.POINTER(ctypes.c_char))]
except AttributeError:
    pass
try:
    amdsmi_gpu_counter_group_supported = _libraries['libamd_smi.so'].amdsmi_gpu_counter_group_supported
    amdsmi_gpu_counter_group_supported.restype = amdsmi_status_t
    amdsmi_gpu_counter_group_supported.argtypes = [amdsmi_processor_handle, amdsmi_event_group_t]
except AttributeError:
    pass
try:
    amdsmi_gpu_create_counter = _libraries['libamd_smi.so'].amdsmi_gpu_create_counter
    amdsmi_gpu_create_counter.restype = amdsmi_status_t
    amdsmi_gpu_create_counter.argtypes = [amdsmi_processor_handle, amdsmi_event_type_t, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_gpu_destroy_counter = _libraries['libamd_smi.so'].amdsmi_gpu_destroy_counter
    amdsmi_gpu_destroy_counter.restype = amdsmi_status_t
    amdsmi_gpu_destroy_counter.argtypes = [amdsmi_event_handle_t]
except AttributeError:
    pass
try:
    amdsmi_gpu_control_counter = _libraries['libamd_smi.so'].amdsmi_gpu_control_counter
    amdsmi_gpu_control_counter.restype = amdsmi_status_t
    amdsmi_gpu_control_counter.argtypes = [amdsmi_event_handle_t, amdsmi_counter_command_t, ctypes.POINTER(None)]
except AttributeError:
    pass
try:
    amdsmi_gpu_read_counter = _libraries['libamd_smi.so'].amdsmi_gpu_read_counter
    amdsmi_gpu_read_counter.restype = amdsmi_status_t
    amdsmi_gpu_read_counter.argtypes = [amdsmi_event_handle_t, ctypes.POINTER(struct_amdsmi_counter_value_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_available_counters = _libraries['libamd_smi.so'].amdsmi_get_gpu_available_counters
    amdsmi_get_gpu_available_counters.restype = amdsmi_status_t
    amdsmi_get_gpu_available_counters.argtypes = [amdsmi_processor_handle, amdsmi_event_group_t, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_compute_process_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_compute_process_info
    amdsmi_get_gpu_compute_process_info.restype = amdsmi_status_t
    amdsmi_get_gpu_compute_process_info.argtypes = [ctypes.POINTER(struct_amdsmi_process_info_t), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_compute_process_info_by_pid = _libraries['libamd_smi.so'].amdsmi_get_gpu_compute_process_info_by_pid
    amdsmi_get_gpu_compute_process_info_by_pid.restype = amdsmi_status_t
    amdsmi_get_gpu_compute_process_info_by_pid.argtypes = [uint32_t, ctypes.POINTER(struct_amdsmi_process_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_compute_process_gpus = _libraries['libamd_smi.so'].amdsmi_get_gpu_compute_process_gpus
    amdsmi_get_gpu_compute_process_gpus.restype = amdsmi_status_t
    amdsmi_get_gpu_compute_process_gpus.argtypes = [uint32_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_gpu_xgmi_error_status = _libraries['libamd_smi.so'].amdsmi_gpu_xgmi_error_status
    amdsmi_gpu_xgmi_error_status.restype = amdsmi_status_t
    amdsmi_gpu_xgmi_error_status.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_xgmi_status_t)]
except AttributeError:
    pass
try:
    amdsmi_reset_gpu_xgmi_error = _libraries['libamd_smi.so'].amdsmi_reset_gpu_xgmi_error
    amdsmi_reset_gpu_xgmi_error.restype = amdsmi_status_t
    amdsmi_reset_gpu_xgmi_error.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_get_xgmi_info = _libraries['libamd_smi.so'].amdsmi_get_xgmi_info
    amdsmi_get_xgmi_info.restype = amdsmi_status_t
    amdsmi_get_xgmi_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_xgmi_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_xgmi_link_status = _libraries['libamd_smi.so'].amdsmi_get_gpu_xgmi_link_status
    amdsmi_get_gpu_xgmi_link_status.restype = amdsmi_status_t
    amdsmi_get_gpu_xgmi_link_status.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_xgmi_link_status_t)]
except AttributeError:
    pass
try:
    amdsmi_get_link_metrics = _libraries['libamd_smi.so'].amdsmi_get_link_metrics
    amdsmi_get_link_metrics.restype = amdsmi_status_t
    amdsmi_get_link_metrics.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_link_metrics_t)]
except AttributeError:
    pass
try:
    amdsmi_topo_get_numa_node_number = _libraries['libamd_smi.so'].amdsmi_topo_get_numa_node_number
    amdsmi_topo_get_numa_node_number.restype = amdsmi_status_t
    amdsmi_topo_get_numa_node_number.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_topo_get_link_weight = _libraries['libamd_smi.so'].amdsmi_topo_get_link_weight
    amdsmi_topo_get_link_weight.restype = amdsmi_status_t
    amdsmi_topo_get_link_weight.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_minmax_bandwidth_between_processors = _libraries['libamd_smi.so'].amdsmi_get_minmax_bandwidth_between_processors
    amdsmi_get_minmax_bandwidth_between_processors.restype = amdsmi_status_t
    amdsmi_get_minmax_bandwidth_between_processors.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_topo_get_link_type = _libraries['libamd_smi.so'].amdsmi_topo_get_link_type
    amdsmi_topo_get_link_type.restype = amdsmi_status_t
    amdsmi_topo_get_link_type.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(amdsmi_link_type_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_cpu_links = _libraries['libamd_smi.so'].amdsmi_get_gpu_cpu_links
    amdsmi_get_gpu_cpu_links.restype = amdsmi_status_t
    amdsmi_get_gpu_cpu_links.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_cpu_link_t)]
except AttributeError:
    pass
try:
    amdsmi_get_link_topology = _libraries['libamd_smi.so'].amdsmi_get_link_topology
    amdsmi_get_link_topology.restype = amdsmi_status_t
    amdsmi_get_link_topology.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_link_topology_t)]
except AttributeError:
    pass
try:
    amdsmi_get_link_topology_nearest = _libraries['libamd_smi.so'].amdsmi_get_link_topology_nearest
    amdsmi_get_link_topology_nearest.restype = amdsmi_status_t
    amdsmi_get_link_topology_nearest.argtypes = [amdsmi_processor_handle, amdsmi_link_type_t, ctypes.POINTER(struct_amdsmi_topology_nearest_t)]
except AttributeError:
    pass
try:
    amdsmi_is_P2P_accessible = _libraries['libamd_smi.so'].amdsmi_is_P2P_accessible
    amdsmi_is_P2P_accessible.restype = amdsmi_status_t
    amdsmi_is_P2P_accessible.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(ctypes.c_bool)]
except AttributeError:
    pass
try:
    amdsmi_topo_get_p2p_status = _libraries['libamd_smi.so'].amdsmi_topo_get_p2p_status
    amdsmi_topo_get_p2p_status.restype = amdsmi_status_t
    amdsmi_topo_get_p2p_status.argtypes = [amdsmi_processor_handle, amdsmi_processor_handle, ctypes.POINTER(amdsmi_link_type_t), ctypes.POINTER(struct_amdsmi_p2p_capability_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_compute_partition = _libraries['libamd_smi.so'].amdsmi_get_gpu_compute_partition
    amdsmi_get_gpu_compute_partition.restype = amdsmi_status_t
    amdsmi_get_gpu_compute_partition.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_compute_partition = _libraries['libamd_smi.so'].amdsmi_set_gpu_compute_partition
    amdsmi_set_gpu_compute_partition.restype = amdsmi_status_t
    amdsmi_set_gpu_compute_partition.argtypes = [amdsmi_processor_handle, amdsmi_compute_partition_type_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_compute_partition_mem_alloc_mode = _libraries['libamd_smi.so'].amdsmi_get_gpu_compute_partition_mem_alloc_mode
    amdsmi_get_gpu_compute_partition_mem_alloc_mode.restype = amdsmi_status_t
    amdsmi_get_gpu_compute_partition_mem_alloc_mode.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_compute_partition_mem_alloc_mode_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_accelerator_partition_mem_alloc_mode = _libraries['libamd_smi.so'].amdsmi_get_gpu_accelerator_partition_mem_alloc_mode
    amdsmi_get_gpu_accelerator_partition_mem_alloc_mode.restype = amdsmi_status_t
    amdsmi_get_gpu_accelerator_partition_mem_alloc_mode.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_accelerator_partition_mem_alloc_mode_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_compute_partition_mem_alloc_mode = _libraries['libamd_smi.so'].amdsmi_set_gpu_compute_partition_mem_alloc_mode
    amdsmi_set_gpu_compute_partition_mem_alloc_mode.restype = amdsmi_status_t
    amdsmi_set_gpu_compute_partition_mem_alloc_mode.argtypes = [amdsmi_processor_handle, amdsmi_compute_partition_mem_alloc_mode_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_accelerator_partition_mem_alloc_mode = _libraries['libamd_smi.so'].amdsmi_set_gpu_accelerator_partition_mem_alloc_mode
    amdsmi_set_gpu_accelerator_partition_mem_alloc_mode.restype = amdsmi_status_t
    amdsmi_set_gpu_accelerator_partition_mem_alloc_mode.argtypes = [amdsmi_processor_handle, amdsmi_accelerator_partition_mem_alloc_mode_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_memory_partition = _libraries['libamd_smi.so'].amdsmi_get_gpu_memory_partition
    amdsmi_get_gpu_memory_partition.restype = amdsmi_status_t
    amdsmi_get_gpu_memory_partition.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_memory_partition = _libraries['libamd_smi.so'].amdsmi_set_gpu_memory_partition
    amdsmi_set_gpu_memory_partition.restype = amdsmi_status_t
    amdsmi_set_gpu_memory_partition.argtypes = [amdsmi_processor_handle, amdsmi_memory_partition_type_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_memory_partition_config = _libraries['libamd_smi.so'].amdsmi_get_gpu_memory_partition_config
    amdsmi_get_gpu_memory_partition_config.restype = amdsmi_status_t
    amdsmi_get_gpu_memory_partition_config.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_memory_partition_config_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_memory_partition_mode = _libraries['libamd_smi.so'].amdsmi_set_gpu_memory_partition_mode
    amdsmi_set_gpu_memory_partition_mode.restype = amdsmi_status_t
    amdsmi_set_gpu_memory_partition_mode.argtypes = [amdsmi_processor_handle, amdsmi_memory_partition_type_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_accelerator_partition_profile_config = _libraries['libamd_smi.so'].amdsmi_get_gpu_accelerator_partition_profile_config
    amdsmi_get_gpu_accelerator_partition_profile_config.restype = amdsmi_status_t
    amdsmi_get_gpu_accelerator_partition_profile_config.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_accelerator_partition_profile_config_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_accelerator_partition_profile = _libraries['libamd_smi.so'].amdsmi_get_gpu_accelerator_partition_profile
    amdsmi_get_gpu_accelerator_partition_profile.restype = amdsmi_status_t
    amdsmi_get_gpu_accelerator_partition_profile.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_accelerator_partition_profile_t), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_accelerator_partition_profile = _libraries['libamd_smi.so'].amdsmi_set_gpu_accelerator_partition_profile
    amdsmi_set_gpu_accelerator_partition_profile.restype = amdsmi_status_t
    amdsmi_set_gpu_accelerator_partition_profile.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_init_gpu_event_notification = _libraries['libamd_smi.so'].amdsmi_init_gpu_event_notification
    amdsmi_init_gpu_event_notification.restype = amdsmi_status_t
    amdsmi_init_gpu_event_notification.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_event_notification_mask = _libraries['libamd_smi.so'].amdsmi_set_gpu_event_notification_mask
    amdsmi_set_gpu_event_notification_mask.restype = amdsmi_status_t
    amdsmi_set_gpu_event_notification_mask.argtypes = [amdsmi_processor_handle, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_event_notification = _libraries['libamd_smi.so'].amdsmi_get_gpu_event_notification
    amdsmi_get_gpu_event_notification.restype = amdsmi_status_t
    amdsmi_get_gpu_event_notification.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_evt_notification_data_t)]
except AttributeError:
    pass
try:
    amdsmi_stop_gpu_event_notification = _libraries['libamd_smi.so'].amdsmi_stop_gpu_event_notification
    amdsmi_stop_gpu_event_notification.restype = amdsmi_status_t
    amdsmi_stop_gpu_event_notification.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_driver_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_driver_info
    amdsmi_get_gpu_driver_info.restype = amdsmi_status_t
    amdsmi_get_gpu_driver_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_driver_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_driver_info_v2 = _libraries['libamd_smi.so'].amdsmi_get_gpu_driver_info_v2
    amdsmi_get_gpu_driver_info_v2.restype = amdsmi_status_t
    amdsmi_get_gpu_driver_info_v2.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_driver_info_v2_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_asic_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_asic_info
    amdsmi_get_gpu_asic_info.restype = amdsmi_status_t
    amdsmi_get_gpu_asic_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_asic_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_kfd_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_kfd_info
    amdsmi_get_gpu_kfd_info.restype = amdsmi_status_t
    amdsmi_get_gpu_kfd_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_kfd_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_vram_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_vram_info
    amdsmi_get_gpu_vram_info.restype = amdsmi_status_t
    amdsmi_get_gpu_vram_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_vram_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_board_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_board_info
    amdsmi_get_gpu_board_info.restype = amdsmi_status_t
    amdsmi_get_gpu_board_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_board_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_power_cap_info = _libraries['libamd_smi.so'].amdsmi_get_power_cap_info
    amdsmi_get_power_cap_info.restype = amdsmi_status_t
    amdsmi_get_power_cap_info.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(struct_amdsmi_power_cap_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_pcie_info = _libraries['libamd_smi.so'].amdsmi_get_pcie_info
    amdsmi_get_pcie_info.restype = amdsmi_status_t
    amdsmi_get_pcie_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_pcie_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_xcd_counter = _libraries['libamd_smi.so'].amdsmi_get_gpu_xcd_counter
    amdsmi_get_gpu_xcd_counter.restype = amdsmi_status_t
    amdsmi_get_gpu_xcd_counter.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16)]
except AttributeError:
    pass
try:
    amdsmi_get_npm_info = _libraries['libamd_smi.so'].amdsmi_get_npm_info
    amdsmi_get_npm_info.restype = amdsmi_status_t
    amdsmi_get_npm_info.argtypes = [amdsmi_node_handle, ctypes.POINTER(struct_amdsmi_npm_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_npm_balancing_mode = _libraries['libamd_smi.so'].amdsmi_get_npm_balancing_mode
    amdsmi_get_npm_balancing_mode.restype = amdsmi_status_t
    amdsmi_get_npm_balancing_mode.argtypes = [amdsmi_node_handle, ctypes.POINTER(amdsmi_npm_balancing_mode_t)]
except AttributeError:
    pass
try:
    amdsmi_set_npm_balancing_mode = _libraries['libamd_smi.so'].amdsmi_set_npm_balancing_mode
    amdsmi_set_npm_balancing_mode.restype = amdsmi_status_t
    amdsmi_set_npm_balancing_mode.argtypes = [amdsmi_node_handle, amdsmi_npm_balancing_mode_t]
except AttributeError:
    pass
try:
    amdsmi_get_npm_supported_balancing_modes = _libraries['libamd_smi.so'].amdsmi_get_npm_supported_balancing_modes
    amdsmi_get_npm_supported_balancing_modes.restype = amdsmi_status_t
    amdsmi_get_npm_supported_balancing_modes.argtypes = [amdsmi_node_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_tray_info = _libraries['libamd_smi.so'].amdsmi_get_tray_info
    amdsmi_get_tray_info.restype = amdsmi_status_t
    amdsmi_get_tray_info.argtypes = [amdsmi_node_handle, ctypes.POINTER(struct_amdsmi_tray_info_t)]
except AttributeError:
    pass
try:
    amdsmi_set_npm_limit = _libraries['libamd_smi.so'].amdsmi_set_npm_limit
    amdsmi_set_npm_limit.restype = amdsmi_status_t
    amdsmi_set_npm_limit.argtypes = [amdsmi_node_handle, uint64_t]
except AttributeError:
    pass
try:
    amdsmi_get_fw_info = _libraries['libamd_smi.so'].amdsmi_get_fw_info
    amdsmi_get_fw_info.restype = amdsmi_status_t
    amdsmi_get_fw_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_fw_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_vbios_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_vbios_info
    amdsmi_get_gpu_vbios_info.restype = amdsmi_status_t
    amdsmi_get_gpu_vbios_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_vbios_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_temp_metric = _libraries['libamd_smi.so'].amdsmi_get_temp_metric
    amdsmi_get_temp_metric.restype = amdsmi_status_t
    amdsmi_get_temp_metric.argtypes = [amdsmi_processor_handle, amdsmi_temperature_type_t, amdsmi_temperature_metric_t, ctypes.POINTER(ctypes.c_int64)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_activity = _libraries['libamd_smi.so'].amdsmi_get_gpu_activity
    amdsmi_get_gpu_activity.restype = amdsmi_status_t
    amdsmi_get_gpu_activity.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_engine_usage_t)]
except AttributeError:
    pass
try:
    amdsmi_get_power_info = _libraries['libamd_smi.so'].amdsmi_get_power_info
    amdsmi_get_power_info.restype = amdsmi_status_t
    amdsmi_get_power_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_power_info_t)]
except AttributeError:
    pass
try:
    amdsmi_is_gpu_power_management_enabled = _libraries['libamd_smi.so'].amdsmi_is_gpu_power_management_enabled
    amdsmi_is_gpu_power_management_enabled.restype = amdsmi_status_t
    amdsmi_is_gpu_power_management_enabled.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_bool)]
except AttributeError:
    pass
try:
    amdsmi_get_clock_info = _libraries['libamd_smi.so'].amdsmi_get_clock_info
    amdsmi_get_clock_info.restype = amdsmi_status_t
    amdsmi_get_clock_info.argtypes = [amdsmi_processor_handle, amdsmi_clk_type_t, ctypes.POINTER(struct_amdsmi_clk_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_vram_usage = _libraries['libamd_smi.so'].amdsmi_get_gpu_vram_usage
    amdsmi_get_gpu_vram_usage.restype = amdsmi_status_t
    amdsmi_get_gpu_vram_usage.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_vram_usage_t)]
except AttributeError:
    pass
try:
    amdsmi_get_violation_status = _libraries['libamd_smi.so'].amdsmi_get_violation_status
    amdsmi_get_violation_status.restype = amdsmi_status_t
    amdsmi_get_violation_status.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_violation_status_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_process_list = _libraries['libamd_smi.so'].amdsmi_get_gpu_process_list
    amdsmi_get_gpu_process_list.restype = amdsmi_status_t
    amdsmi_get_gpu_process_list.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_proc_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_process_list_by_pid = _libraries['libamd_smi.so'].amdsmi_get_gpu_process_list_by_pid
    amdsmi_get_gpu_process_list_by_pid.restype = amdsmi_status_t
    amdsmi_get_gpu_process_list_by_pid.argtypes = [ctypes.POINTER(ctypes.POINTER(None)), uint32_t, ctypes.POINTER(struct_amdsmi_proc_info_by_pid_t), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ptl_state = _libraries['libamd_smi.so'].amdsmi_get_gpu_ptl_state
    amdsmi_get_gpu_ptl_state.restype = amdsmi_status_t
    amdsmi_get_gpu_ptl_state.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_bool)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_ptl_state = _libraries['libamd_smi.so'].amdsmi_set_gpu_ptl_state
    amdsmi_set_gpu_ptl_state.restype = amdsmi_status_t
    amdsmi_set_gpu_ptl_state.argtypes = [amdsmi_processor_handle, ctypes.c_bool]
except AttributeError:
    pass
try:
    amdsmi_get_gpu_ptl_formats = _libraries['libamd_smi.so'].amdsmi_get_gpu_ptl_formats
    amdsmi_get_gpu_ptl_formats.restype = amdsmi_status_t
    amdsmi_get_gpu_ptl_formats.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_ptl_data_format_t), ctypes.POINTER(amdsmi_ptl_data_format_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_ptl_formats = _libraries['libamd_smi.so'].amdsmi_set_gpu_ptl_formats
    amdsmi_set_gpu_ptl_formats.restype = amdsmi_status_t
    amdsmi_set_gpu_ptl_formats.argtypes = [amdsmi_processor_handle, amdsmi_ptl_data_format_t, amdsmi_ptl_data_format_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_handles = _libraries['libamd_smi.so'].amdsmi_get_cpu_handles
    amdsmi_get_cpu_handles.restype = amdsmi_status_t
    amdsmi_get_cpu_handles.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_cpucore_handles = _libraries['libamd_smi.so'].amdsmi_get_cpucore_handles
    amdsmi_get_cpucore_handles.restype = amdsmi_status_t
    amdsmi_get_cpucore_handles.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(None))]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_energy = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_energy
    amdsmi_get_cpu_core_energy.restype = amdsmi_status_t
    amdsmi_get_cpu_core_energy.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_energy = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_energy
    amdsmi_get_cpu_socket_energy.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_energy.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint64)]
except AttributeError:
    pass
try:
    amdsmi_get_threads_per_core = _libraries['libamd_smi.so'].amdsmi_get_threads_per_core
    amdsmi_get_threads_per_core.restype = amdsmi_status_t
    amdsmi_get_threads_per_core.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_hsmp_driver_version = _libraries['libamd_smi.so'].amdsmi_get_cpu_hsmp_driver_version
    amdsmi_get_cpu_hsmp_driver_version.restype = amdsmi_status_t
    amdsmi_get_cpu_hsmp_driver_version.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_hsmp_driver_version_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_smu_fw_version = _libraries['libamd_smi.so'].amdsmi_get_cpu_smu_fw_version
    amdsmi_get_cpu_smu_fw_version.restype = amdsmi_status_t
    amdsmi_get_cpu_smu_fw_version.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_smu_fw_version_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_hsmp_proto_ver = _libraries['libamd_smi.so'].amdsmi_get_cpu_hsmp_proto_ver
    amdsmi_get_cpu_hsmp_proto_ver.restype = amdsmi_status_t
    amdsmi_get_cpu_hsmp_proto_ver.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_prochot_status = _libraries['libamd_smi.so'].amdsmi_get_cpu_prochot_status
    amdsmi_get_cpu_prochot_status.restype = amdsmi_status_t
    amdsmi_get_cpu_prochot_status.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_fclk_mclk = _libraries['libamd_smi.so'].amdsmi_get_cpu_fclk_mclk
    amdsmi_get_cpu_fclk_mclk.restype = amdsmi_status_t
    amdsmi_get_cpu_fclk_mclk.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_cclk_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_cclk_limit
    amdsmi_get_cpu_cclk_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_cclk_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_current_active_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_current_active_freq_limit
    amdsmi_get_cpu_socket_current_active_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_current_active_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.POINTER(ctypes.c_char))]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_freq_range = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_freq_range
    amdsmi_get_cpu_socket_freq_range.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_freq_range.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_current_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_current_freq_limit
    amdsmi_get_cpu_core_current_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_core_current_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_rail_isofreq_policy = _libraries['libamd_smi.so'].amdsmi_set_cpu_rail_isofreq_policy
    amdsmi_set_cpu_rail_isofreq_policy.restype = amdsmi_status_t
    amdsmi_set_cpu_rail_isofreq_policy.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_bool)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_rail_isofreq_policy = _libraries['libamd_smi.so'].amdsmi_get_cpu_rail_isofreq_policy
    amdsmi_get_cpu_rail_isofreq_policy.restype = amdsmi_status_t
    amdsmi_get_cpu_rail_isofreq_policy.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_dfc_ctrl = _libraries['libamd_smi.so'].amdsmi_set_cpu_dfc_ctrl
    amdsmi_set_cpu_dfc_ctrl.restype = amdsmi_status_t
    amdsmi_set_cpu_dfc_ctrl.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_dfc_ctrl = _libraries['libamd_smi.so'].amdsmi_get_cpu_dfc_ctrl
    amdsmi_get_cpu_dfc_ctrl.restype = amdsmi_status_t
    amdsmi_get_cpu_dfc_ctrl.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_boostlimit = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_boostlimit
    amdsmi_get_cpu_core_boostlimit.restype = amdsmi_status_t
    amdsmi_get_cpu_core_boostlimit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_c0_residency = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_c0_residency
    amdsmi_get_cpu_socket_c0_residency.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_c0_residency.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_core_boostlimit = _libraries['libamd_smi.so'].amdsmi_set_cpu_core_boostlimit
    amdsmi_set_cpu_core_boostlimit.restype = amdsmi_status_t
    amdsmi_set_cpu_core_boostlimit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_socket_boostlimit = _libraries['libamd_smi.so'].amdsmi_set_cpu_socket_boostlimit
    amdsmi_set_cpu_socket_boostlimit.restype = amdsmi_status_t
    amdsmi_set_cpu_socket_boostlimit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_floor_freq_limit
    amdsmi_get_cpu_core_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_core_floor_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_floor_freq_limit
    amdsmi_get_cpu_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_floor_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_core_eff_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_core_eff_floor_freq_limit
    amdsmi_get_cpu_core_eff_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_core_eff_floor_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_eff_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_eff_floor_freq_limit
    amdsmi_get_cpu_eff_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_eff_floor_freq_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_core_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_set_cpu_core_floor_freq_limit
    amdsmi_set_cpu_core_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_set_cpu_core_floor_freq_limit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_set_cpu_floor_freq_limit
    amdsmi_set_cpu_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_set_cpu_floor_freq_limit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_msr_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_set_cpu_msr_floor_freq_limit
    amdsmi_set_cpu_msr_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_set_cpu_msr_floor_freq_limit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_core_msr_floor_freq_limit = _libraries['libamd_smi.so'].amdsmi_set_cpu_core_msr_floor_freq_limit
    amdsmi_set_cpu_core_msr_floor_freq_limit.restype = amdsmi_status_t
    amdsmi_set_cpu_core_msr_floor_freq_limit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_freq_range = _libraries['libamd_smi.so'].amdsmi_get_cpu_freq_range
    amdsmi_get_cpu_freq_range.restype = amdsmi_status_t
    amdsmi_get_cpu_freq_range.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_sdps_limit = _libraries['libamd_smi.so'].amdsmi_set_cpu_sdps_limit
    amdsmi_set_cpu_sdps_limit.restype = amdsmi_status_t
    amdsmi_set_cpu_sdps_limit.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_sdps_limit = _libraries['libamd_smi.so'].amdsmi_get_cpu_sdps_limit
    amdsmi_get_cpu_sdps_limit.restype = amdsmi_status_t
    amdsmi_get_cpu_sdps_limit.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_ddr_bw = _libraries['libamd_smi.so'].amdsmi_get_cpu_ddr_bw
    amdsmi_get_cpu_ddr_bw.restype = amdsmi_status_t
    amdsmi_get_cpu_ddr_bw.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_ddr_bw_metrics_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_temperature = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_temperature
    amdsmi_get_cpu_socket_temperature.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_temperature.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_tdelta = _libraries['libamd_smi.so'].amdsmi_get_cpu_tdelta
    amdsmi_get_cpu_tdelta.restype = amdsmi_status_t
    amdsmi_get_cpu_tdelta.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_svi3_vr_controller_temp = _libraries['libamd_smi.so'].amdsmi_get_cpu_svi3_vr_controller_temp
    amdsmi_get_cpu_svi3_vr_controller_temp.restype = amdsmi_status_t
    amdsmi_get_cpu_svi3_vr_controller_temp.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_dimm_temp_range_and_refresh_rate = _libraries['libamd_smi.so'].amdsmi_get_cpu_dimm_temp_range_and_refresh_rate
    amdsmi_get_cpu_dimm_temp_range_and_refresh_rate.restype = amdsmi_status_t
    amdsmi_get_cpu_dimm_temp_range_and_refresh_rate.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(struct_amdsmi_temp_range_refresh_rate_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_dimm_power_consumption = _libraries['libamd_smi.so'].amdsmi_get_cpu_dimm_power_consumption
    amdsmi_get_cpu_dimm_power_consumption.restype = amdsmi_status_t
    amdsmi_get_cpu_dimm_power_consumption.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(struct_amdsmi_dimm_power_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_dimm_thermal_sensor = _libraries['libamd_smi.so'].amdsmi_get_cpu_dimm_thermal_sensor
    amdsmi_get_cpu_dimm_thermal_sensor.restype = amdsmi_status_t
    amdsmi_get_cpu_dimm_thermal_sensor.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(struct_amdsmi_dimm_thermal_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_dimm_sb_reg = _libraries['libamd_smi.so'].amdsmi_get_cpu_dimm_sb_reg
    amdsmi_get_cpu_dimm_sb_reg.restype = amdsmi_status_t
    amdsmi_get_cpu_dimm_sb_reg.argtypes = [amdsmi_processor_handle, uint32_t, uint32_t, uint32_t, uint32_t, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_dimm_sb_reg = _libraries['libamd_smi.so'].amdsmi_set_cpu_dimm_sb_reg
    amdsmi_set_cpu_dimm_sb_reg.restype = amdsmi_status_t
    amdsmi_set_cpu_dimm_sb_reg.argtypes = [amdsmi_processor_handle, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_xgmi_width = _libraries['libamd_smi.so'].amdsmi_set_cpu_xgmi_width
    amdsmi_set_cpu_xgmi_width.restype = amdsmi_status_t
    amdsmi_set_cpu_xgmi_width.argtypes = [amdsmi_processor_handle, uint8_t, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_xgmi_width = _libraries['libamd_smi.so'].amdsmi_get_cpu_xgmi_width
    amdsmi_get_cpu_xgmi_width.restype = amdsmi_status_t
    amdsmi_get_cpu_xgmi_width.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_gmi3_link_width_range = _libraries['libamd_smi.so'].amdsmi_set_cpu_gmi3_link_width_range
    amdsmi_set_cpu_gmi3_link_width_range.restype = amdsmi_status_t
    amdsmi_set_cpu_gmi3_link_width_range.argtypes = [amdsmi_processor_handle, uint8_t, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_cpu_apb_enable = _libraries['libamd_smi.so'].amdsmi_cpu_apb_enable
    amdsmi_cpu_apb_enable.restype = amdsmi_status_t
    amdsmi_cpu_apb_enable.argtypes = [amdsmi_processor_handle]
except AttributeError:
    pass
try:
    amdsmi_cpu_apb_disable = _libraries['libamd_smi.so'].amdsmi_cpu_apb_disable
    amdsmi_cpu_apb_disable.restype = amdsmi_status_t
    amdsmi_cpu_apb_disable.argtypes = [amdsmi_processor_handle, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_apb_status = _libraries['libamd_smi.so'].amdsmi_get_cpu_apb_status
    amdsmi_get_cpu_apb_status.restype = amdsmi_status_t
    amdsmi_get_cpu_apb_status.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_socket_lclk_dpm_level = _libraries['libamd_smi.so'].amdsmi_set_cpu_socket_lclk_dpm_level
    amdsmi_set_cpu_socket_lclk_dpm_level.restype = amdsmi_status_t
    amdsmi_set_cpu_socket_lclk_dpm_level.argtypes = [amdsmi_processor_handle, uint8_t, uint8_t, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_lclk_dpm_level = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_lclk_dpm_level
    amdsmi_get_cpu_socket_lclk_dpm_level.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_lclk_dpm_level.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(struct_amdsmi_dpm_level_t)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_pcie_link_rate = _libraries['libamd_smi.so'].amdsmi_set_cpu_pcie_link_rate
    amdsmi_set_cpu_pcie_link_rate.restype = amdsmi_status_t
    amdsmi_set_cpu_pcie_link_rate.argtypes = [amdsmi_processor_handle, uint8_t, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_df_pstate_range = _libraries['libamd_smi.so'].amdsmi_set_cpu_df_pstate_range
    amdsmi_set_cpu_df_pstate_range.restype = amdsmi_status_t
    amdsmi_set_cpu_df_pstate_range.argtypes = [amdsmi_processor_handle, uint8_t, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_df_pstate_range = _libraries['libamd_smi.so'].amdsmi_get_cpu_df_pstate_range
    amdsmi_get_cpu_df_pstate_range.restype = amdsmi_status_t
    amdsmi_get_cpu_df_pstate_range.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_xgmi_pstate_range = _libraries['libamd_smi.so'].amdsmi_set_cpu_xgmi_pstate_range
    amdsmi_set_cpu_xgmi_pstate_range.restype = amdsmi_status_t
    amdsmi_set_cpu_xgmi_pstate_range.argtypes = [amdsmi_processor_handle, uint8_t, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_xgmi_pstate_range = _libraries['libamd_smi.so'].amdsmi_get_cpu_xgmi_pstate_range
    amdsmi_get_cpu_xgmi_pstate_range.restype = amdsmi_status_t
    amdsmi_get_cpu_xgmi_pstate_range.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_pc6_enable = _libraries['libamd_smi.so'].amdsmi_get_cpu_pc6_enable
    amdsmi_get_cpu_pc6_enable.restype = amdsmi_status_t
    amdsmi_get_cpu_pc6_enable.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_pc6_enable = _libraries['libamd_smi.so'].amdsmi_set_cpu_pc6_enable
    amdsmi_set_cpu_pc6_enable.restype = amdsmi_status_t
    amdsmi_set_cpu_pc6_enable.argtypes = [amdsmi_processor_handle, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_cc6_enable = _libraries['libamd_smi.so'].amdsmi_get_cpu_cc6_enable
    amdsmi_get_cpu_cc6_enable.restype = amdsmi_status_t
    amdsmi_get_cpu_cc6_enable.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_ubyte)]
except AttributeError:
    pass
try:
    amdsmi_set_cpu_cc6_enable = _libraries['libamd_smi.so'].amdsmi_set_cpu_cc6_enable
    amdsmi_set_cpu_cc6_enable.restype = amdsmi_status_t
    amdsmi_set_cpu_cc6_enable.argtypes = [amdsmi_processor_handle, uint8_t]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_current_io_bandwidth = _libraries['libamd_smi.so'].amdsmi_get_cpu_current_io_bandwidth
    amdsmi_get_cpu_current_io_bandwidth.restype = amdsmi_status_t
    amdsmi_get_cpu_current_io_bandwidth.argtypes = [amdsmi_processor_handle, amdsmi_link_id_bw_type_t, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_current_xgmi_bw = _libraries['libamd_smi.so'].amdsmi_get_cpu_current_xgmi_bw
    amdsmi_get_cpu_current_xgmi_bw.restype = amdsmi_status_t
    amdsmi_get_cpu_current_xgmi_bw.argtypes = [amdsmi_processor_handle, amdsmi_link_id_bw_type_t, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_hsmp_metrics_table_version = _libraries['libamd_smi.so'].amdsmi_get_hsmp_metrics_table_version
    amdsmi_get_hsmp_metrics_table_version.restype = amdsmi_status_t
    amdsmi_get_hsmp_metrics_table_version.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_hsmp_metrics_table = _libraries['libamd_smi.so'].amdsmi_get_hsmp_metrics_table
    amdsmi_get_hsmp_metrics_table.restype = amdsmi_status_t
    amdsmi_get_hsmp_metrics_table.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_hsmp_metrics_table_t)]
except AttributeError:
    pass
try:
    amdsmi_first_online_core_on_cpu_socket = _libraries['libamd_smi.so'].amdsmi_first_online_core_on_cpu_socket
    amdsmi_first_online_core_on_cpu_socket.restype = amdsmi_status_t
    amdsmi_first_online_core_on_cpu_socket.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_family = _libraries['libamd_smi.so'].amdsmi_get_cpu_family
    amdsmi_get_cpu_family.restype = amdsmi_status_t
    amdsmi_get_cpu_family.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_model = _libraries['libamd_smi.so'].amdsmi_get_cpu_model
    amdsmi_get_cpu_model.restype = amdsmi_status_t
    amdsmi_get_cpu_model.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_model_name = _libraries['libamd_smi.so'].amdsmi_get_cpu_model_name
    amdsmi_get_cpu_model_name.restype = amdsmi_status_t
    amdsmi_get_cpu_model_name.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_cpu_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_esmi_err_msg = _libraries['libamd_smi.so'].amdsmi_get_esmi_err_msg
    amdsmi_get_esmi_err_msg.restype = amdsmi_status_t
    amdsmi_get_esmi_err_msg.argtypes = [amdsmi_status_t, ctypes.POINTER(ctypes.POINTER(ctypes.c_char))]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_cores_per_socket = _libraries['libamd_smi.so'].amdsmi_get_cpu_cores_per_socket
    amdsmi_get_cpu_cores_per_socket.restype = amdsmi_status_t
    amdsmi_get_cpu_cores_per_socket.argtypes = [uint32_t, ctypes.POINTER(struct_amdsmi_sock_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_socket_count = _libraries['libamd_smi.so'].amdsmi_get_cpu_socket_count
    amdsmi_get_cpu_socket_count.restype = amdsmi_status_t
    amdsmi_get_cpu_socket_count.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_cpu_enabled_commands = _libraries['libamd_smi.so'].amdsmi_get_cpu_enabled_commands
    amdsmi_get_cpu_enabled_commands.restype = amdsmi_status_t
    amdsmi_get_cpu_enabled_commands.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_bool), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_driver_info = _libraries['libamd_smi.so'].amdsmi_get_nic_driver_info
    amdsmi_get_nic_driver_info.restype = amdsmi_status_t
    amdsmi_get_nic_driver_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_driver_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_asic_info = _libraries['libamd_smi.so'].amdsmi_get_nic_asic_info
    amdsmi_get_nic_asic_info.restype = amdsmi_status_t
    amdsmi_get_nic_asic_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_asic_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_type = _libraries['libamd_smi.so'].amdsmi_get_nic_type
    amdsmi_get_nic_type.restype = amdsmi_status_t
    amdsmi_get_nic_type.argtypes = [amdsmi_processor_handle, ctypes.POINTER(amdsmi_nic_type_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_capability = _libraries['libamd_smi.so'].amdsmi_get_nic_capability
    amdsmi_get_nic_capability.restype = amdsmi_status_t
    amdsmi_get_nic_capability.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_bus_info = _libraries['libamd_smi.so'].amdsmi_get_nic_bus_info
    amdsmi_get_nic_bus_info.restype = amdsmi_status_t
    amdsmi_get_nic_bus_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_bus_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_numa_info = _libraries['libamd_smi.so'].amdsmi_get_nic_numa_info
    amdsmi_get_nic_numa_info.restype = amdsmi_status_t
    amdsmi_get_nic_numa_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_numa_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_port_info = _libraries['libamd_smi.so'].amdsmi_get_nic_port_info
    amdsmi_get_nic_port_info.restype = amdsmi_status_t
    amdsmi_get_nic_port_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_port_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_port_ifindex = _libraries['libamd_smi.so'].amdsmi_get_nic_port_ifindex
    amdsmi_get_nic_port_ifindex.restype = amdsmi_status_t
    amdsmi_get_nic_port_ifindex.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint32)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_rdma_dev_info = _libraries['libamd_smi.so'].amdsmi_get_nic_rdma_dev_info
    amdsmi_get_nic_rdma_dev_info.restype = amdsmi_status_t
    amdsmi_get_nic_rdma_dev_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_rdma_devices_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_rdma_port_statistics = _libraries['libamd_smi.so'].amdsmi_get_nic_rdma_port_statistics
    amdsmi_get_nic_rdma_port_statistics.restype = amdsmi_status_t
    amdsmi_get_nic_rdma_port_statistics.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_nic_stat_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_fw_info = _libraries['libamd_smi.so'].amdsmi_get_nic_fw_info
    amdsmi_get_nic_fw_info.restype = amdsmi_status_t
    amdsmi_get_nic_fw_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_fw_info_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_telemetry = _libraries['libamd_smi.so'].amdsmi_get_nic_telemetry
    amdsmi_get_nic_telemetry.restype = amdsmi_status_t
    amdsmi_get_nic_telemetry.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_nic_telemetry_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_hwmon_sensors = _libraries['libamd_smi.so'].amdsmi_get_nic_hwmon_sensors
    amdsmi_get_nic_hwmon_sensors.restype = amdsmi_status_t
    amdsmi_get_nic_hwmon_sensors.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_nic_sensor_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_port_statistics = _libraries['libamd_smi.so'].amdsmi_get_nic_port_statistics
    amdsmi_get_nic_port_statistics.restype = amdsmi_status_t
    amdsmi_get_nic_port_statistics.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_nic_stat_t)]
except AttributeError:
    pass

# values for enumeration 'amdsmi_nic_stat_scope_t'
amdsmi_nic_stat_scope_t__enumvalues = {
    0: 'AMDSMI_NIC_STAT_SCOPE_DEFAULT',
    1: 'AMDSMI_NIC_STAT_SCOPE_EXTENDED',
}
AMDSMI_NIC_STAT_SCOPE_DEFAULT = 0
AMDSMI_NIC_STAT_SCOPE_EXTENDED = 1
amdsmi_nic_stat_scope_t = ctypes.c_uint32 # enum
try:
    amdsmi_get_nic_vendor_statistics = _libraries['libamd_smi.so'].amdsmi_get_nic_vendor_statistics
    amdsmi_get_nic_vendor_statistics.restype = amdsmi_status_t
    amdsmi_get_nic_vendor_statistics.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_nic_stat_t)]
except AttributeError:
    pass
try:
    amdsmi_get_nic_vendor_statistics_with_scope = _libraries['libamd_smi.so'].amdsmi_get_nic_vendor_statistics_with_scope
    amdsmi_get_nic_vendor_statistics_with_scope.restype = amdsmi_status_t
    amdsmi_get_nic_vendor_statistics_with_scope.argtypes = [amdsmi_processor_handle, uint32_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_nic_stat_t), amdsmi_nic_stat_scope_t]
except AttributeError:
    pass
class struct_amdsmi_ampp_field_t(Structure):
    pass

struct_amdsmi_ampp_field_t._pack_ = 1 # source:False
struct_amdsmi_ampp_field_t._layout_ = 'ms'
struct_amdsmi_ampp_field_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('unit', ctypes.c_char * 256),
    ('value', ctypes.c_int64),
    ('limit_min', ctypes.c_int64),
    ('limit_max', ctypes.c_int64),
    ('has_limits', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte * 3),
    ('reserved', ctypes.c_uint32 * 4),
    ('PADDING_1', ctypes.c_ubyte * 4),
]

amdsmi_ampp_field_t = struct_amdsmi_ampp_field_t
class struct_amdsmi_ampp_profile_t(Structure):
    pass

struct_amdsmi_ampp_profile_t._pack_ = 1 # source:False
struct_amdsmi_ampp_profile_t._layout_ = 'ms'
struct_amdsmi_ampp_profile_t._fields_ = [
    ('name', ctypes.c_char * 256),
    ('index', ctypes.c_uint32),
    ('is_active', ctypes.c_bool),
    ('is_writable', ctypes.c_bool),
    ('is_configured', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte),
    ('reserved', ctypes.c_uint32 * 4),
]

amdsmi_ampp_profile_t = struct_amdsmi_ampp_profile_t
try:
    amdsmi_get_ampp_profiles = _libraries['libamd_smi.so'].amdsmi_get_ampp_profiles
    amdsmi_get_ampp_profiles.restype = amdsmi_status_t
    amdsmi_get_ampp_profiles.argtypes = [amdsmi_processor_handle, ctypes.c_char * 256, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_ampp_profile_t)]
except AttributeError:
    pass
try:
    amdsmi_get_ampp_fields = _libraries['libamd_smi.so'].amdsmi_get_ampp_fields
    amdsmi_get_ampp_fields.restype = amdsmi_status_t
    amdsmi_get_ampp_fields.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(struct_amdsmi_ampp_field_t)]
except AttributeError:
    pass
try:
    amdsmi_activate_ampp_profile = _libraries['libamd_smi.so'].amdsmi_activate_ampp_profile
    amdsmi_activate_ampp_profile.restype = amdsmi_status_t
    amdsmi_activate_ampp_profile.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char)]
except AttributeError:
    pass
try:
    amdsmi_configure_ampp_profile = _libraries['libamd_smi.so'].amdsmi_configure_ampp_profile
    amdsmi_configure_ampp_profile.restype = amdsmi_status_t
    amdsmi_configure_ampp_profile.argtypes = [amdsmi_processor_handle, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(struct_amdsmi_ampp_field_t), uint32_t]
except AttributeError:
    pass
class struct_amdsmi_uma_carveout_option_t(Structure):
    pass

struct_amdsmi_uma_carveout_option_t._pack_ = 1 # source:False
struct_amdsmi_uma_carveout_option_t._layout_ = 'ms'
struct_amdsmi_uma_carveout_option_t._fields_ = [
    ('index', ctypes.c_uint32),
    ('description', ctypes.c_char * 256),
]

amdsmi_uma_carveout_option_t = struct_amdsmi_uma_carveout_option_t
class struct_amdsmi_uma_carveout_info_t(Structure):
    pass

struct_amdsmi_uma_carveout_info_t._pack_ = 1 # source:False
struct_amdsmi_uma_carveout_info_t._layout_ = 'ms'
struct_amdsmi_uma_carveout_info_t._fields_ = [
    ('current_index', ctypes.c_uint32),
    ('num_options', ctypes.c_uint32),
    ('options', struct_amdsmi_uma_carveout_option_t * 16),
]

amdsmi_uma_carveout_info_t = struct_amdsmi_uma_carveout_info_t
class struct_amdsmi_ttm_info_t(Structure):
    pass

struct_amdsmi_ttm_info_t._pack_ = 1 # source:False
struct_amdsmi_ttm_info_t._layout_ = 'ms'
struct_amdsmi_ttm_info_t._fields_ = [
    ('current_pages', ctypes.c_uint64),
]

amdsmi_ttm_info_t = struct_amdsmi_ttm_info_t
try:
    amdsmi_get_gpu_uma_carveout_info = _libraries['libamd_smi.so'].amdsmi_get_gpu_uma_carveout_info
    amdsmi_get_gpu_uma_carveout_info.restype = amdsmi_status_t
    amdsmi_get_gpu_uma_carveout_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_uma_carveout_info_t)]
except AttributeError:
    pass
try:
    amdsmi_set_gpu_uma_carveout = _libraries['libamd_smi.so'].amdsmi_set_gpu_uma_carveout
    amdsmi_set_gpu_uma_carveout.restype = amdsmi_status_t
    amdsmi_set_gpu_uma_carveout.argtypes = [amdsmi_processor_handle, uint32_t]
except AttributeError:
    pass
try:
    amdsmi_get_ttm_info = _libraries['libamd_smi.so'].amdsmi_get_ttm_info
    amdsmi_get_ttm_info.restype = amdsmi_status_t
    amdsmi_get_ttm_info.argtypes = [ctypes.POINTER(struct_amdsmi_ttm_info_t)]
except AttributeError:
    pass
try:
    amdsmi_set_ttm_pages_limit = _libraries['libamd_smi.so'].amdsmi_set_ttm_pages_limit
    amdsmi_set_ttm_pages_limit.restype = amdsmi_status_t
    amdsmi_set_ttm_pages_limit.argtypes = [uint64_t]
except AttributeError:
    pass
try:
    amdsmi_reset_ttm_pages_limit = _libraries['libamd_smi.so'].amdsmi_reset_ttm_pages_limit
    amdsmi_reset_ttm_pages_limit.restype = amdsmi_status_t
    amdsmi_reset_ttm_pages_limit.argtypes = []
except AttributeError:
    pass

# values for enumeration 'amdsmi_hawk_insertion_priority_t'
amdsmi_hawk_insertion_priority_t__enumvalues = {
    0: 'AMDSMI_HAWK_INSERTION_PRIORITY_OPPORTUNISTIC',
    1: 'AMDSMI_HAWK_INSERTION_PRIORITY_GUARANTEED',
    2: 'AMDSMI_HAWK_INSERTION_PRIORITY_DYNAMIC',
    2: 'AMDSMI_HAWK_INSERTION_PRIORITY_LAST',
}
AMDSMI_HAWK_INSERTION_PRIORITY_OPPORTUNISTIC = 0
AMDSMI_HAWK_INSERTION_PRIORITY_GUARANTEED = 1
AMDSMI_HAWK_INSERTION_PRIORITY_DYNAMIC = 2
AMDSMI_HAWK_INSERTION_PRIORITY_LAST = 2
amdsmi_hawk_insertion_priority_t = ctypes.c_uint32 # enum

# values for enumeration 'amdsmi_power_stabilization_param_id_t'
amdsmi_power_stabilization_param_id_t__enumvalues = {
    0: 'AMDSMI_POWER_STABILIZATION_PARAM_ENABLE',
    1: 'AMDSMI_POWER_STABILIZATION_PARAM_POWER_FLOOR',
    2: 'AMDSMI_POWER_STABILIZATION_PARAM_DELAY',
    3: 'AMDSMI_POWER_STABILIZATION_PARAM_INSERTION_PRIORITY',
    4: 'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_ENABLE',
    5: 'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_UP_RATE',
    6: 'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_DOWN_RATE',
    7: 'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MIN_TIME_AT_POWER_FLOOR',
    8: 'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_STOP_DELAY',
    8: 'AMDSMI_POWER_STABILIZATION_PARAM_LAST',
}
AMDSMI_POWER_STABILIZATION_PARAM_ENABLE = 0
AMDSMI_POWER_STABILIZATION_PARAM_POWER_FLOOR = 1
AMDSMI_POWER_STABILIZATION_PARAM_DELAY = 2
AMDSMI_POWER_STABILIZATION_PARAM_INSERTION_PRIORITY = 3
AMDSMI_POWER_STABILIZATION_PARAM_RAMP_ENABLE = 4
AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_UP_RATE = 5
AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_DOWN_RATE = 6
AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MIN_TIME_AT_POWER_FLOOR = 7
AMDSMI_POWER_STABILIZATION_PARAM_RAMP_STOP_DELAY = 8
AMDSMI_POWER_STABILIZATION_PARAM_LAST = 8
amdsmi_power_stabilization_param_id_t = ctypes.c_uint32 # enum
class struct_amdsmi_power_stabilization_info_t(Structure):
    pass

struct_amdsmi_power_stabilization_info_t._pack_ = 1 # source:False
struct_amdsmi_power_stabilization_info_t._layout_ = 'ms'
struct_amdsmi_power_stabilization_info_t._fields_ = [
    ('host_control_enabled', ctypes.c_bool),
    ('enabled', ctypes.c_bool),
    ('PADDING_0', ctypes.c_ubyte * 2),
    ('power_floor', ctypes.c_uint32),
    ('delay', ctypes.c_uint32),
    ('insertion_priority', amdsmi_hawk_insertion_priority_t),
    ('ramp_enabled', ctypes.c_bool),
    ('PADDING_1', ctypes.c_ubyte * 3),
    ('ramp_max_ramp_up_rate', ctypes.c_uint32),
    ('ramp_max_ramp_down_rate', ctypes.c_uint32),
    ('ramp_min_time_at_power_floor', ctypes.c_uint32),
    ('ramp_stop_delay', ctypes.c_uint32),
    ('PADDING_2', ctypes.c_ubyte * 4),
    ('reserved', ctypes.c_uint64 * 11),
]

amdsmi_power_stabilization_info_t = struct_amdsmi_power_stabilization_info_t
try:
    amdsmi_get_power_stabilization_info = _libraries['libamd_smi.so'].amdsmi_get_power_stabilization_info
    amdsmi_get_power_stabilization_info.restype = amdsmi_status_t
    amdsmi_get_power_stabilization_info.argtypes = [amdsmi_processor_handle, ctypes.POINTER(struct_amdsmi_power_stabilization_info_t)]
except AttributeError:
    pass
int64_t = ctypes.c_int64
try:
    amdsmi_set_power_stabilization_param = _libraries['libamd_smi.so'].amdsmi_set_power_stabilization_param
    amdsmi_set_power_stabilization_param.restype = amdsmi_status_t
    amdsmi_set_power_stabilization_param.argtypes = [amdsmi_processor_handle, amdsmi_power_stabilization_param_id_t, int64_t]
except AttributeError:
    pass
__all__ = \
    ['AGG_BW0', 'AMDSMI_ACCELERATOR_DECODER',
    'AMDSMI_ACCELERATOR_DMA', 'AMDSMI_ACCELERATOR_ENCODER',
    'AMDSMI_ACCELERATOR_JPEG', 'AMDSMI_ACCELERATOR_MAX',
    'AMDSMI_ACCELERATOR_PARTITION_CPX',
    'AMDSMI_ACCELERATOR_PARTITION_DPX',
    'AMDSMI_ACCELERATOR_PARTITION_INVALID',
    'AMDSMI_ACCELERATOR_PARTITION_MAX',
    'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_ALL',
    'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_CAPPING',
    'AMDSMI_ACCELERATOR_PARTITION_MEM_ALLOC_INVALID',
    'AMDSMI_ACCELERATOR_PARTITION_QPX',
    'AMDSMI_ACCELERATOR_PARTITION_SPX',
    'AMDSMI_ACCELERATOR_PARTITION_TPX', 'AMDSMI_ACCELERATOR_XCC',
    'AMDSMI_AFFINITY_SCOPE_NODE', 'AMDSMI_AFFINITY_SCOPE_SOCKET',
    'AMDSMI_AGG_BW0', 'AMDSMI_CACHE_PROPERTY_CPU_CACHE',
    'AMDSMI_CACHE_PROPERTY_DATA_CACHE',
    'AMDSMI_CACHE_PROPERTY_ENABLED',
    'AMDSMI_CACHE_PROPERTY_INST_CACHE',
    'AMDSMI_CACHE_PROPERTY_SIMD_CACHE', 'AMDSMI_CARD_FORM_FACTOR_CEM',
    'AMDSMI_CARD_FORM_FACTOR_EAM', 'AMDSMI_CARD_FORM_FACTOR_OAM',
    'AMDSMI_CARD_FORM_FACTOR_PCIE', 'AMDSMI_CARD_FORM_FACTOR_UNKNOWN',
    'AMDSMI_CLK_LIMIT_MAX', 'AMDSMI_CLK_LIMIT_MIN',
    'AMDSMI_CLK_TYPE_DCEF', 'AMDSMI_CLK_TYPE_DCLK0',
    'AMDSMI_CLK_TYPE_DCLK1', 'AMDSMI_CLK_TYPE_DF',
    'AMDSMI_CLK_TYPE_FIRST', 'AMDSMI_CLK_TYPE_GFX',
    'AMDSMI_CLK_TYPE_MEM', 'AMDSMI_CLK_TYPE_PCIE',
    'AMDSMI_CLK_TYPE_SOC', 'AMDSMI_CLK_TYPE_SYS',
    'AMDSMI_CLK_TYPE_VCLK0', 'AMDSMI_CLK_TYPE_VCLK1',
    'AMDSMI_CLK_TYPE__MAX', 'AMDSMI_CNTR_CMD_START',
    'AMDSMI_CNTR_CMD_STOP', 'AMDSMI_COARSE_DECODER_ACTIVITY',
    'AMDSMI_COARSE_GRAIN_GFX_ACTIVITY',
    'AMDSMI_COARSE_GRAIN_MEM_ACTIVITY',
    'AMDSMI_COMPUTE_PARTITION_CPX', 'AMDSMI_COMPUTE_PARTITION_DPX',
    'AMDSMI_COMPUTE_PARTITION_INVALID',
    'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_ALL',
    'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_CAPPING',
    'AMDSMI_COMPUTE_PARTITION_MEM_ALLOC_INVALID',
    'AMDSMI_COMPUTE_PARTITION_QPX', 'AMDSMI_COMPUTE_PARTITION_SPX',
    'AMDSMI_COMPUTE_PARTITION_TPX',
    'AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_P',
    'AMDSMI_COMPUTE_TRAY_TYPE_HELIOS_R',
    'AMDSMI_COMPUTE_TRAY_TYPE_TITAN',
    'AMDSMI_COMPUTE_TRAY_TYPE_UNKNOWN', 'AMDSMI_CONTAINER_DOCKER',
    'AMDSMI_CONTAINER_LXC', 'AMDSMI_CPER_NOTIFY_TYPE_BOOT',
    'AMDSMI_CPER_NOTIFY_TYPE_CMC', 'AMDSMI_CPER_NOTIFY_TYPE_CPE',
    'AMDSMI_CPER_NOTIFY_TYPE_CXL_COMPONENT',
    'AMDSMI_CPER_NOTIFY_TYPE_DMAR', 'AMDSMI_CPER_NOTIFY_TYPE_INIT',
    'AMDSMI_CPER_NOTIFY_TYPE_MCE', 'AMDSMI_CPER_NOTIFY_TYPE_NMI',
    'AMDSMI_CPER_NOTIFY_TYPE_PCIE', 'AMDSMI_CPER_NOTIFY_TYPE_PEI',
    'AMDSMI_CPER_NOTIFY_TYPE_SEA', 'AMDSMI_CPER_NOTIFY_TYPE_SEI',
    'AMDSMI_CPER_SEV_FATAL', 'AMDSMI_CPER_SEV_NON_FATAL_CORRECTED',
    'AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED', 'AMDSMI_CPER_SEV_NUM',
    'AMDSMI_CPER_SEV_UNUSED', 'AMDSMI_CUID_COMPONENT_CPU',
    'AMDSMI_CUID_COMPONENT_GENC', 'AMDSMI_CUID_COMPONENT_GENPCIE',
    'AMDSMI_CUID_COMPONENT_GPU', 'AMDSMI_CUID_COMPONENT_MEMORY',
    'AMDSMI_CUID_COMPONENT_NIC', 'AMDSMI_CUID_COMPONENT_NPU',
    'AMDSMI_CUID_COMPONENT_OTHER', 'AMDSMI_CUID_COMPONENT_PLATFORM',
    'AMDSMI_CUID_COMPONENT_RACK', 'AMDSMI_CUID_COMPONENT_RACKTRAY',
    'AMDSMI_CUID_COMPONENT_STORAGE', 'AMDSMI_CUID_COMPONENT_UNKNOWN',
    'AMDSMI_CUID_SOURCE_DRIVER', 'AMDSMI_CUID_SOURCE_LIBRARY',
    'AMDSMI_CUID_SOURCE_UNKNOWN', 'AMDSMI_DEV_PERF_LEVEL_AUTO',
    'AMDSMI_DEV_PERF_LEVEL_DETERMINISM',
    'AMDSMI_DEV_PERF_LEVEL_FIRST', 'AMDSMI_DEV_PERF_LEVEL_HIGH',
    'AMDSMI_DEV_PERF_LEVEL_LAST', 'AMDSMI_DEV_PERF_LEVEL_LOW',
    'AMDSMI_DEV_PERF_LEVEL_MANUAL',
    'AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_MCLK',
    'AMDSMI_DEV_PERF_LEVEL_STABLE_MIN_SCLK',
    'AMDSMI_DEV_PERF_LEVEL_STABLE_PEAK',
    'AMDSMI_DEV_PERF_LEVEL_STABLE_STD',
    'AMDSMI_DEV_PERF_LEVEL_UNKNOWN', 'AMDSMI_DRIVER_PACKAGE_DKMS',
    'AMDSMI_DRIVER_PACKAGE_KMOD', 'AMDSMI_DRIVER_PACKAGE_NONE',
    'AMDSMI_EVNT_FIRST', 'AMDSMI_EVNT_GRP_INVALID',
    'AMDSMI_EVNT_GRP_XGMI', 'AMDSMI_EVNT_GRP_XGMI_DATA_OUT',
    'AMDSMI_EVNT_LAST', 'AMDSMI_EVNT_XGMI_0_BEATS_TX',
    'AMDSMI_EVNT_XGMI_0_NOP_TX', 'AMDSMI_EVNT_XGMI_0_REQUEST_TX',
    'AMDSMI_EVNT_XGMI_0_RESPONSE_TX', 'AMDSMI_EVNT_XGMI_1_BEATS_TX',
    'AMDSMI_EVNT_XGMI_1_NOP_TX', 'AMDSMI_EVNT_XGMI_1_REQUEST_TX',
    'AMDSMI_EVNT_XGMI_1_RESPONSE_TX', 'AMDSMI_EVNT_XGMI_DATA_OUT_0',
    'AMDSMI_EVNT_XGMI_DATA_OUT_1', 'AMDSMI_EVNT_XGMI_DATA_OUT_2',
    'AMDSMI_EVNT_XGMI_DATA_OUT_3', 'AMDSMI_EVNT_XGMI_DATA_OUT_4',
    'AMDSMI_EVNT_XGMI_DATA_OUT_5', 'AMDSMI_EVNT_XGMI_DATA_OUT_FIRST',
    'AMDSMI_EVNT_XGMI_DATA_OUT_LAST', 'AMDSMI_EVNT_XGMI_FIRST',
    'AMDSMI_EVNT_XGMI_LAST', 'AMDSMI_EVT_NOTIF_FIRST',
    'AMDSMI_EVT_NOTIF_GPU_POST_RESET',
    'AMDSMI_EVT_NOTIF_GPU_PRE_RESET', 'AMDSMI_EVT_NOTIF_LAST',
    'AMDSMI_EVT_NOTIF_MIGRATE_END', 'AMDSMI_EVT_NOTIF_MIGRATE_START',
    'AMDSMI_EVT_NOTIF_NONE', 'AMDSMI_EVT_NOTIF_PAGE_FAULT_END',
    'AMDSMI_EVT_NOTIF_PAGE_FAULT_START',
    'AMDSMI_EVT_NOTIF_PROCESS_END', 'AMDSMI_EVT_NOTIF_PROCESS_START',
    'AMDSMI_EVT_NOTIF_QUEUE_EVICTION',
    'AMDSMI_EVT_NOTIF_QUEUE_RESTORE',
    'AMDSMI_EVT_NOTIF_THERMAL_THROTTLE',
    'AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU', 'AMDSMI_EVT_NOTIF_VMFAULT',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ACTIVE',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_CONFIGURED',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_ERROR',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_READY',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNCONFIGURED',
    'AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_UNKNOWN',
    'AMDSMI_FABRIC_ACTIVE_ACCELERATORS_BITMAP_SIZE',
    'AMDSMI_FABRIC_MAX_LOCAL_GPUS',
    'AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_ALIASING',
    'AMDSMI_FABRIC_NPA_ADDRESS_MODE_SOURCE_IDENTIFICATION',
    'AMDSMI_FABRIC_NPA_ADDRESS_MODE_UNKNOWN',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_CRYPTO',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_NETPORT',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_DERIVED_UALOE',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_INVALID',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_ALL_KNOWN',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_CRYPTO',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_NETPORT',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_DERIVED_UALOE',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_NETPORT',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_PFC',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_SWITCH',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_UALOE',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_MAX',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_NETPORT',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_PFC',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_SWITCH',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_UALOE',
    'AMDSMI_FABRIC_TELEMETRY_CATEGORY_UNKNOWN',
    'AMDSMI_FABRIC_TYPE_UALINK', 'AMDSMI_FABRIC_TYPE_UALLINK',
    'AMDSMI_FABRIC_TYPE_UALOE', 'AMDSMI_FABRIC_TYPE_UNKNOWN',
    'AMDSMI_FINE_DECODER_ACTIVITY', 'AMDSMI_FINE_GRAIN_GFX_ACTIVITY',
    'AMDSMI_FINE_GRAIN_MEM_ACTIVITY', 'AMDSMI_FREQ_IND_INVALID',
    'AMDSMI_FREQ_IND_MAX', 'AMDSMI_FREQ_IND_MIN', 'AMDSMI_FW_ID_ASD',
    'AMDSMI_FW_ID_CP_CE', 'AMDSMI_FW_ID_CP_ME',
    'AMDSMI_FW_ID_CP_MEC1', 'AMDSMI_FW_ID_CP_MEC2',
    'AMDSMI_FW_ID_CP_MEC_JT1', 'AMDSMI_FW_ID_CP_MEC_JT2',
    'AMDSMI_FW_ID_CP_MES', 'AMDSMI_FW_ID_CP_PFP',
    'AMDSMI_FW_ID_CP_PM4', 'AMDSMI_FW_ID_DFC', 'AMDSMI_FW_ID_DMCU',
    'AMDSMI_FW_ID_DMCU_ERAM', 'AMDSMI_FW_ID_DMCU_ISR',
    'AMDSMI_FW_ID_DRV_CAP', 'AMDSMI_FW_ID_FIRST',
    'AMDSMI_FW_ID_IMU_DRAM', 'AMDSMI_FW_ID_IMU_IRAM',
    'AMDSMI_FW_ID_ISP', 'AMDSMI_FW_ID_MC', 'AMDSMI_FW_ID_MES_KIQ',
    'AMDSMI_FW_ID_MES_STACK', 'AMDSMI_FW_ID_MES_THREAD1',
    'AMDSMI_FW_ID_MES_THREAD1_STACK', 'AMDSMI_FW_ID_MMSCH',
    'AMDSMI_FW_ID_PLDM_BUNDLE', 'AMDSMI_FW_ID_PM',
    'AMDSMI_FW_ID_PPTABLE', 'AMDSMI_FW_ID_PSP_BL',
    'AMDSMI_FW_ID_PSP_DBG', 'AMDSMI_FW_ID_PSP_INTF',
    'AMDSMI_FW_ID_PSP_KEYDB', 'AMDSMI_FW_ID_PSP_SOC',
    'AMDSMI_FW_ID_PSP_SOSDRV', 'AMDSMI_FW_ID_PSP_SPL',
    'AMDSMI_FW_ID_PSP_SYSDRV', 'AMDSMI_FW_ID_PSP_TOC',
    'AMDSMI_FW_ID_REG_ACCESS_WHITELIST', 'AMDSMI_FW_ID_RLC',
    'AMDSMI_FW_ID_RLCV_LX7', 'AMDSMI_FW_ID_RLC_P',
    'AMDSMI_FW_ID_RLC_RESTORE_LIST_CNTL',
    'AMDSMI_FW_ID_RLC_RESTORE_LIST_GPM_MEM',
    'AMDSMI_FW_ID_RLC_RESTORE_LIST_SRM_MEM',
    'AMDSMI_FW_ID_RLC_SAVE_RESTORE_LIST', 'AMDSMI_FW_ID_RLC_SRLG',
    'AMDSMI_FW_ID_RLC_SRLS', 'AMDSMI_FW_ID_RLC_V',
    'AMDSMI_FW_ID_RLX6', 'AMDSMI_FW_ID_RLX6_CORE1',
    'AMDSMI_FW_ID_RLX6_DRAM_BOOT',
    'AMDSMI_FW_ID_RLX6_DRAM_BOOT_CORE1', 'AMDSMI_FW_ID_RS64_ME',
    'AMDSMI_FW_ID_RS64_MEC', 'AMDSMI_FW_ID_RS64_MEC_P0_DATA',
    'AMDSMI_FW_ID_RS64_MEC_P1_DATA', 'AMDSMI_FW_ID_RS64_MEC_P2_DATA',
    'AMDSMI_FW_ID_RS64_MEC_P3_DATA', 'AMDSMI_FW_ID_RS64_ME_P0_DATA',
    'AMDSMI_FW_ID_RS64_ME_P1_DATA', 'AMDSMI_FW_ID_RS64_PFP',
    'AMDSMI_FW_ID_RS64_PFP_P0_DATA', 'AMDSMI_FW_ID_RS64_PFP_P1_DATA',
    'AMDSMI_FW_ID_SDMA0', 'AMDSMI_FW_ID_SDMA1', 'AMDSMI_FW_ID_SDMA2',
    'AMDSMI_FW_ID_SDMA3', 'AMDSMI_FW_ID_SDMA4', 'AMDSMI_FW_ID_SDMA5',
    'AMDSMI_FW_ID_SDMA6', 'AMDSMI_FW_ID_SDMA7',
    'AMDSMI_FW_ID_SDMA_TH0', 'AMDSMI_FW_ID_SDMA_TH1',
    'AMDSMI_FW_ID_SEC_POLICY_STAGE2', 'AMDSMI_FW_ID_SMU',
    'AMDSMI_FW_ID_TA_RAS', 'AMDSMI_FW_ID_TA_XGMI', 'AMDSMI_FW_ID_UVD',
    'AMDSMI_FW_ID_VCE', 'AMDSMI_FW_ID_VCN', 'AMDSMI_FW_ID__MAX',
    'AMDSMI_GPU_BLOCK_ATHUB', 'AMDSMI_GPU_BLOCK_ATU',
    'AMDSMI_GPU_BLOCK_CS', 'AMDSMI_GPU_BLOCK_DACC_BE',
    'AMDSMI_GPU_BLOCK_DF', 'AMDSMI_GPU_BLOCK_ECLR',
    'AMDSMI_GPU_BLOCK_FIRST', 'AMDSMI_GPU_BLOCK_FUSE',
    'AMDSMI_GPU_BLOCK_GFX', 'AMDSMI_GPU_BLOCK_HDP',
    'AMDSMI_GPU_BLOCK_IH', 'AMDSMI_GPU_BLOCK_INVALID',
    'AMDSMI_GPU_BLOCK_JPEG', 'AMDSMI_GPU_BLOCK_KPX_SERDES',
    'AMDSMI_GPU_BLOCK_LAST', 'AMDSMI_GPU_BLOCK_LSDMA',
    'AMDSMI_GPU_BLOCK_MCA', 'AMDSMI_GPU_BLOCK_MMHUB',
    'AMDSMI_GPU_BLOCK_MMSCH', 'AMDSMI_GPU_BLOCK_MP0',
    'AMDSMI_GPU_BLOCK_MP1', 'AMDSMI_GPU_BLOCK_MP5',
    'AMDSMI_GPU_BLOCK_MPART', 'AMDSMI_GPU_BLOCK_MPIFOE',
    'AMDSMI_GPU_BLOCK_MPIO', 'AMDSMI_GPU_BLOCK_MPRAS',
    'AMDSMI_GPU_BLOCK_NBIF', 'AMDSMI_GPU_BLOCK_NBIO',
    'AMDSMI_GPU_BLOCK_OXRP', 'AMDSMI_GPU_BLOCK_PCIE_BIF',
    'AMDSMI_GPU_BLOCK_PCIE_PL', 'AMDSMI_GPU_BLOCK_PCS_XGMI',
    'AMDSMI_GPU_BLOCK_PIE', 'AMDSMI_GPU_BLOCK_RESERVED',
    'AMDSMI_GPU_BLOCK_SDMA', 'AMDSMI_GPU_BLOCK_SEM',
    'AMDSMI_GPU_BLOCK_SHUB', 'AMDSMI_GPU_BLOCK_SMN',
    'AMDSMI_GPU_BLOCK_SSBDCI', 'AMDSMI_GPU_BLOCK_UCIE_PCS',
    'AMDSMI_GPU_BLOCK_UMC', 'AMDSMI_GPU_BLOCK_VCN',
    'AMDSMI_GPU_BLOCK_XGMI_WAFL',
    'AMDSMI_HAWK_INSERTION_PRIORITY_DYNAMIC',
    'AMDSMI_HAWK_INSERTION_PRIORITY_GUARANTEED',
    'AMDSMI_HAWK_INSERTION_PRIORITY_LAST',
    'AMDSMI_HAWK_INSERTION_PRIORITY_OPPORTUNISTIC',
    'AMDSMI_INIT_ALL_PROCESSORS', 'AMDSMI_INIT_AMD_APUS',
    'AMDSMI_INIT_AMD_CPUS', 'AMDSMI_INIT_AMD_GPUS',
    'AMDSMI_INIT_AMD_NICS', 'AMDSMI_INIT_NON_AMD_CPUS',
    'AMDSMI_INIT_NON_AMD_GPUS', 'AMDSMI_LINK_STATUS_DISABLED',
    'AMDSMI_LINK_STATUS_ENABLED', 'AMDSMI_LINK_STATUS_ERROR',
    'AMDSMI_LINK_STATUS_INACTIVE', 'AMDSMI_LINK_TYPE_INTERNAL',
    'AMDSMI_LINK_TYPE_NOT_APPLICABLE', 'AMDSMI_LINK_TYPE_NUMA',
    'AMDSMI_LINK_TYPE_PCIE', 'AMDSMI_LINK_TYPE_UNKNOWN',
    'AMDSMI_LINK_TYPE_XGMI', 'AMDSMI_LINK_TYPE_XNUMA',
    'AMDSMI_MEMORY_PARTITION_NPS1', 'AMDSMI_MEMORY_PARTITION_NPS2',
    'AMDSMI_MEMORY_PARTITION_NPS4', 'AMDSMI_MEMORY_PARTITION_NPS8',
    'AMDSMI_MEMORY_PARTITION_UNKNOWN',
    'AMDSMI_MEM_PAGE_STATUS_PENDING',
    'AMDSMI_MEM_PAGE_STATUS_RESERVED',
    'AMDSMI_MEM_PAGE_STATUS_UNRESERVABLE', 'AMDSMI_MEM_TYPE_FIRST',
    'AMDSMI_MEM_TYPE_GTT', 'AMDSMI_MEM_TYPE_LAST',
    'AMDSMI_MEM_TYPE_VIS_VRAM', 'AMDSMI_MEM_TYPE_VRAM',
    'AMDSMI_METRIC_CATEGORY_POWER',
    'AMDSMI_METRIC_CATEGORY_TEMPERATURE',
    'AMDSMI_METRIC_CATEGORY_VOLTAGE', 'AMDSMI_METRIC_UNIT_BOOL',
    'AMDSMI_METRIC_UNIT_MICROWATT',
    'AMDSMI_METRIC_UNIT_MILLIDEGREE_CELSIUS',
    'AMDSMI_METRIC_UNIT_MILLIVOLT', 'AMDSMI_MM_UVD', 'AMDSMI_MM_VCE',
    'AMDSMI_MM_VCN', 'AMDSMI_MM__MAX', 'AMDSMI_NIC_CAP_FWCTL',
    'AMDSMI_NIC_CAP_NETDEV', 'AMDSMI_NIC_HEALTH_ERROR',
    'AMDSMI_NIC_HEALTH_HEALTHY', 'AMDSMI_NIC_HEALTH_UNKNOWN',
    'AMDSMI_NIC_HEALTH_UNSUPPORTED', 'AMDSMI_NIC_HEALTH_WARNING',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_CAP',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_CRIT',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_EMERGENCY',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_LCRIT',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_MAX',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_MIN',
    'AMDSMI_NIC_SENSOR_NAME_ALARM_SHUTDOWN',
    'AMDSMI_NIC_SENSOR_NAME_CAP', 'AMDSMI_NIC_SENSOR_NAME_CRIT',
    'AMDSMI_NIC_SENSOR_NAME_EMERGENCY',
    'AMDSMI_NIC_SENSOR_NAME_INPUT', 'AMDSMI_NIC_SENSOR_NAME_LCRIT',
    'AMDSMI_NIC_SENSOR_NAME_MAX', 'AMDSMI_NIC_SENSOR_NAME_MIN',
    'AMDSMI_NIC_SENSOR_NAME_SHUTDOWN',
    'AMDSMI_NIC_SENSOR_NAME_UNKNOWN', 'AMDSMI_NIC_STAT_SCOPE_DEFAULT',
    'AMDSMI_NIC_STAT_SCOPE_EXTENDED', 'AMDSMI_NIC_TYPE_AINIC',
    'AMDSMI_NIC_TYPE_OTHER', 'AMDSMI_NIC_TYPE_UALOE',
    'AMDSMI_NIC_TYPE_UNKNOWN',
    'AMDSMI_NPM_BALANCING_MODE_FREQUENCY_BALANCING',
    'AMDSMI_NPM_BALANCING_MODE_INVALID',
    'AMDSMI_NPM_BALANCING_MODE_MAX',
    'AMDSMI_NPM_BALANCING_MODE_POWER_BALANCING',
    'AMDSMI_NPM_STATUS_DISABLED', 'AMDSMI_NPM_STATUS_ENABLED',
    'AMDSMI_POWER_CAP_TYPE_PPT0', 'AMDSMI_POWER_CAP_TYPE_PPT1',
    'AMDSMI_POWER_STABILIZATION_PARAM_DELAY',
    'AMDSMI_POWER_STABILIZATION_PARAM_ENABLE',
    'AMDSMI_POWER_STABILIZATION_PARAM_INSERTION_PRIORITY',
    'AMDSMI_POWER_STABILIZATION_PARAM_LAST',
    'AMDSMI_POWER_STABILIZATION_PARAM_POWER_FLOOR',
    'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_ENABLE',
    'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_DOWN_RATE',
    'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MAX_RAMP_UP_RATE',
    'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_MIN_TIME_AT_POWER_FLOOR',
    'AMDSMI_POWER_STABILIZATION_PARAM_RAMP_STOP_DELAY',
    'AMDSMI_PROCESSOR_TYPE_AMD_APU', 'AMDSMI_PROCESSOR_TYPE_AMD_CPU',
    'AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE',
    'AMDSMI_PROCESSOR_TYPE_AMD_GPU', 'AMDSMI_PROCESSOR_TYPE_AMD_NIC',
    'AMDSMI_PROCESSOR_TYPE_BRCM_NIC',
    'AMDSMI_PROCESSOR_TYPE_BRCM_SWITCH',
    'AMDSMI_PROCESSOR_TYPE_NON_AMD_CPU',
    'AMDSMI_PROCESSOR_TYPE_NON_AMD_GPU',
    'AMDSMI_PROCESSOR_TYPE_UNKNOWN', 'AMDSMI_PTL_DATA_FORMAT_BF16',
    'AMDSMI_PTL_DATA_FORMAT_F16', 'AMDSMI_PTL_DATA_FORMAT_F32',
    'AMDSMI_PTL_DATA_FORMAT_F64', 'AMDSMI_PTL_DATA_FORMAT_F8',
    'AMDSMI_PTL_DATA_FORMAT_I8', 'AMDSMI_PTL_DATA_FORMAT_INVALID',
    'AMDSMI_PTL_DATA_FORMAT_VECTOR',
    'AMDSMI_PWR_PROF_PRST_3D_FULL_SCR_MASK',
    'AMDSMI_PWR_PROF_PRST_BOOTUP_DEFAULT',
    'AMDSMI_PWR_PROF_PRST_COMPUTE_MASK',
    'AMDSMI_PWR_PROF_PRST_CUSTOM_MASK',
    'AMDSMI_PWR_PROF_PRST_INVALID', 'AMDSMI_PWR_PROF_PRST_LAST',
    'AMDSMI_PWR_PROF_PRST_POWER_SAVING_MASK',
    'AMDSMI_PWR_PROF_PRST_VIDEO_MASK', 'AMDSMI_PWR_PROF_PRST_VR_MASK',
    'AMDSMI_RAS_ERR_STATE_DISABLED', 'AMDSMI_RAS_ERR_STATE_ENABLED',
    'AMDSMI_RAS_ERR_STATE_INVALID', 'AMDSMI_RAS_ERR_STATE_LAST',
    'AMDSMI_RAS_ERR_STATE_MULT_UC', 'AMDSMI_RAS_ERR_STATE_NONE',
    'AMDSMI_RAS_ERR_STATE_PARITY', 'AMDSMI_RAS_ERR_STATE_POISON',
    'AMDSMI_RAS_ERR_STATE_SING_C', 'AMDSMI_RD_BW0', 'AMDSMI_REG_PCIE',
    'AMDSMI_REG_USR', 'AMDSMI_REG_USR1', 'AMDSMI_REG_WAFL',
    'AMDSMI_REG_XGMI', 'AMDSMI_STATUS_ADDRESS_FAULT',
    'AMDSMI_STATUS_AMDGPU_RESTART_ERR', 'AMDSMI_STATUS_API_FAILED',
    'AMDSMI_STATUS_ARG_PTR_NULL', 'AMDSMI_STATUS_BUSY',
    'AMDSMI_STATUS_CORRUPTED_EEPROM',
    'AMDSMI_STATUS_DIRECTORY_NOT_FOUND',
    'AMDSMI_STATUS_DRIVER_NOT_LOADED', 'AMDSMI_STATUS_DRM_ERROR',
    'AMDSMI_STATUS_FAIL_LOAD_MODULE',
    'AMDSMI_STATUS_FAIL_LOAD_SYMBOL', 'AMDSMI_STATUS_FILE_ERROR',
    'AMDSMI_STATUS_FILE_NOT_FOUND', 'AMDSMI_STATUS_HSMP_TIMEOUT',
    'AMDSMI_STATUS_INIT_ERROR', 'AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS',
    'AMDSMI_STATUS_INSUFFICIENT_SIZE',
    'AMDSMI_STATUS_INTERNAL_EXCEPTION', 'AMDSMI_STATUS_INTERRUPT',
    'AMDSMI_STATUS_INVAL', 'AMDSMI_STATUS_IO',
    'AMDSMI_STATUS_IPC_ERROR', 'AMDSMI_STATUS_MAP_ERROR',
    'AMDSMI_STATUS_MORE_DATA', 'AMDSMI_STATUS_NON_AMD_CPU',
    'AMDSMI_STATUS_NOT_FOUND', 'AMDSMI_STATUS_NOT_INIT',
    'AMDSMI_STATUS_NOT_SUPPORTED',
    'AMDSMI_STATUS_NOT_YET_IMPLEMENTED', 'AMDSMI_STATUS_NO_DATA',
    'AMDSMI_STATUS_NO_DRV', 'AMDSMI_STATUS_NO_ENERGY_DRV',
    'AMDSMI_STATUS_NO_HSMP_DRV', 'AMDSMI_STATUS_NO_HSMP_MSG_SUP',
    'AMDSMI_STATUS_NO_HSMP_SUP', 'AMDSMI_STATUS_NO_MSR_DRV',
    'AMDSMI_STATUS_NO_PERM', 'AMDSMI_STATUS_NO_SLOT',
    'AMDSMI_STATUS_OUT_OF_RESOURCES',
    'AMDSMI_STATUS_REFCOUNT_OVERFLOW', 'AMDSMI_STATUS_RETRY',
    'AMDSMI_STATUS_SETTING_UNAVAILABLE', 'AMDSMI_STATUS_SUCCESS',
    'AMDSMI_STATUS_TIMEOUT', 'AMDSMI_STATUS_UNEXPECTED_DATA',
    'AMDSMI_STATUS_UNEXPECTED_SIZE', 'AMDSMI_STATUS_UNKNOWN_ERROR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_2',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_3',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_4',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_FIRST',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC_HSC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_LAST',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_2_3_3V3_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_0_1_HSC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_2_3_HSC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_6_7_3V3_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_4_5_HSC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_OAM_6_7_HSC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_0V9_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_0_1_2_3_1V2_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_2_3_0V9_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_4_5_6_7_1V2_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_RETIMER_6_7_0V9_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_BACK',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_0V72_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA_3V3_VR',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FRONT',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_IBC',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM1',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_OAM7',
    'AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_UFPGA',
    'AMDSMI_TEMPERATURE_TYPE_EDGE', 'AMDSMI_TEMPERATURE_TYPE_FIRST',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_LAST',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_54V_FUSE',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FPGA',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_0',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_1',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_2',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_3',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_1',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_2',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_3',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_LAST',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_B_VR',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_D_VR',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_IBC_2',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_OAM_X_VDD18_VR',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_0',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_1',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_2',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_3',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_4',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_5',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_6',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_7',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_8',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_9',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_B_POL',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_HBM_D_POL',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_VDD_18_POL',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_A',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075_GTA_C',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_B',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_HBM_D',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_075_UCIE',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_B',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_11_HBM_D',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_B',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_D',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_A',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOCIO_C',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_A',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_SOC_C',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD0',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD1',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD2',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_VDD3',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X0',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X1',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_B',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_04_HBM_D',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAA',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_A',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_065_UCIEAM_C',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_E32',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_A',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_11_GTA_C',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_B',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDIO_HBM_D',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_085_HBM',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDD_USR',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_FIRST',
    'AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_LAST',
    'AMDSMI_TEMPERATURE_TYPE_HBM_0', 'AMDSMI_TEMPERATURE_TYPE_HBM_1',
    'AMDSMI_TEMPERATURE_TYPE_HBM_2', 'AMDSMI_TEMPERATURE_TYPE_HBM_3',
    'AMDSMI_TEMPERATURE_TYPE_HOTSPOT',
    'AMDSMI_TEMPERATURE_TYPE_JUNCTION', 'AMDSMI_TEMPERATURE_TYPE_PLX',
    'AMDSMI_TEMPERATURE_TYPE_VRAM', 'AMDSMI_TEMPERATURE_TYPE__MAX',
    'AMDSMI_TEMP_CRITICAL', 'AMDSMI_TEMP_CRITICAL_HYST',
    'AMDSMI_TEMP_CRIT_MIN', 'AMDSMI_TEMP_CRIT_MIN_HYST',
    'AMDSMI_TEMP_CURRENT', 'AMDSMI_TEMP_EMERGENCY',
    'AMDSMI_TEMP_EMERGENCY_HYST', 'AMDSMI_TEMP_FIRST',
    'AMDSMI_TEMP_HIGHEST', 'AMDSMI_TEMP_LAST', 'AMDSMI_TEMP_LOWEST',
    'AMDSMI_TEMP_MAX', 'AMDSMI_TEMP_MAX_HYST', 'AMDSMI_TEMP_MIN',
    'AMDSMI_TEMP_MIN_HYST', 'AMDSMI_TEMP_OFFSET',
    'AMDSMI_TEMP_SHUTDOWN', 'AMDSMI_UTILIZATION_COUNTER_FIRST',
    'AMDSMI_UTILIZATION_COUNTER_LAST',
    'AMDSMI_VIRTUALIZATION_MODE_BAREMETAL',
    'AMDSMI_VIRTUALIZATION_MODE_GUEST',
    'AMDSMI_VIRTUALIZATION_MODE_HOST',
    'AMDSMI_VIRTUALIZATION_MODE_PASSTHROUGH',
    'AMDSMI_VIRTUALIZATION_MODE_UNKNOWN', 'AMDSMI_VOLT_AVERAGE',
    'AMDSMI_VOLT_CURRENT', 'AMDSMI_VOLT_FIRST', 'AMDSMI_VOLT_HIGHEST',
    'AMDSMI_VOLT_LAST', 'AMDSMI_VOLT_LOWEST', 'AMDSMI_VOLT_MAX',
    'AMDSMI_VOLT_MAX_CRIT', 'AMDSMI_VOLT_MIN', 'AMDSMI_VOLT_MIN_CRIT',
    'AMDSMI_VOLT_TYPE_FIRST', 'AMDSMI_VOLT_TYPE_INVALID',
    'AMDSMI_VOLT_TYPE_LAST', 'AMDSMI_VOLT_TYPE_VDDBOARD',
    'AMDSMI_VOLT_TYPE_VDDGFX', 'AMDSMI_VRAM_TYPE_DDR2',
    'AMDSMI_VRAM_TYPE_DDR3', 'AMDSMI_VRAM_TYPE_DDR4',
    'AMDSMI_VRAM_TYPE_DDR5', 'AMDSMI_VRAM_TYPE_GDDR1',
    'AMDSMI_VRAM_TYPE_GDDR2', 'AMDSMI_VRAM_TYPE_GDDR3',
    'AMDSMI_VRAM_TYPE_GDDR4', 'AMDSMI_VRAM_TYPE_GDDR5',
    'AMDSMI_VRAM_TYPE_GDDR6', 'AMDSMI_VRAM_TYPE_GDDR7',
    'AMDSMI_VRAM_TYPE_HBM', 'AMDSMI_VRAM_TYPE_HBM2',
    'AMDSMI_VRAM_TYPE_HBM2E', 'AMDSMI_VRAM_TYPE_HBM3',
    'AMDSMI_VRAM_TYPE_HBM3E', 'AMDSMI_VRAM_TYPE_HBM4',
    'AMDSMI_VRAM_TYPE_LPDDR4', 'AMDSMI_VRAM_TYPE_LPDDR5',
    'AMDSMI_VRAM_TYPE_UNKNOWN', 'AMDSMI_VRAM_TYPE__MAX',
    'AMDSMI_WR_BW0', 'AMDSMI_XGMI_LINK_DISABLE',
    'AMDSMI_XGMI_LINK_DOWN', 'AMDSMI_XGMI_LINK_UP',
    'AMDSMI_XGMI_STATUS_ERROR', 'AMDSMI_XGMI_STATUS_MULTIPLE_ERRORS',
    'AMDSMI_XGMI_STATUS_NO_ERRORS', 'CLK_LIMIT_MAX', 'CLK_LIMIT_MIN',
    'RD_BW0', 'WR_BW0', 'amd_metrics_table_header_t',
    'amdsmi_accelerator_partition_mem_alloc_mode_t',
    'amdsmi_accelerator_partition_profile_config_t',
    'amdsmi_accelerator_partition_profile_t',
    'amdsmi_accelerator_partition_resource_profile_t',
    'amdsmi_accelerator_partition_resource_type_t',
    'amdsmi_accelerator_partition_type_t',
    'amdsmi_activate_ampp_profile', 'amdsmi_affinity_scope_t',
    'amdsmi_alloc_fabric_telemetry', 'amdsmi_ampp_field_t',
    'amdsmi_ampp_profile_t', 'amdsmi_apu_metrics_t',
    'amdsmi_asic_info_t', 'amdsmi_bdf_t', 'amdsmi_bit_field_t',
    'amdsmi_board_info_t', 'amdsmi_cache_property_type_t',
    'amdsmi_card_form_factor_t', 'amdsmi_clean_gpu_local_data',
    'amdsmi_clk_info_t', 'amdsmi_clk_limit_type_t',
    'amdsmi_clk_type_t', 'amdsmi_compute_partition_mem_alloc_mode_t',
    'amdsmi_compute_partition_type_t', 'amdsmi_compute_tray_type_t',
    'amdsmi_configure_ampp_profile', 'amdsmi_container_types_t',
    'amdsmi_counter_command_t', 'amdsmi_counter_value_t',
    'amdsmi_cper_guid_t', 'amdsmi_cper_hdr_t',
    'amdsmi_cper_notify_type_t', 'amdsmi_cper_sev_t',
    'amdsmi_cper_timestamp_t', 'amdsmi_cper_valid_bits_t',
    'amdsmi_cpu_apb_disable', 'amdsmi_cpu_apb_enable',
    'amdsmi_cpu_info_t', 'amdsmi_cpu_link_t', 'amdsmi_cpu_util_t',
    'amdsmi_cpusocket_handle', 'amdsmi_cuid_component_t',
    'amdsmi_cuid_component_type_t', 'amdsmi_cuid_info_t',
    'amdsmi_cuid_source_t', 'amdsmi_ddr_bw_metrics_t',
    'amdsmi_dev_perf_level_t', 'amdsmi_dimm_power_t',
    'amdsmi_dimm_thermal_t', 'amdsmi_dpm_level_t',
    'amdsmi_dpm_policy_entry_t', 'amdsmi_dpm_policy_t',
    'amdsmi_driver_info_t', 'amdsmi_driver_info_v2_t',
    'amdsmi_driver_package_t', 'amdsmi_engine_usage_t',
    'amdsmi_enumeration_info_t', 'amdsmi_error_count_t',
    'amdsmi_event_group_t', 'amdsmi_event_handle_t',
    'amdsmi_event_type_t', 'amdsmi_evt_notification_data_t',
    'amdsmi_evt_notification_type_t',
    'amdsmi_fabric_accelerator_vpod_state_t', 'amdsmi_fabric_info_t',
    'amdsmi_fabric_info_v1_t', 'amdsmi_fabric_label_t',
    'amdsmi_fabric_npa_address_mode_t',
    'amdsmi_fabric_size_constants_t',
    'amdsmi_fabric_telem_id_to_string',
    'amdsmi_fabric_telemetry_category_mask_t',
    'amdsmi_fabric_telemetry_category_t',
    'amdsmi_fabric_telemetry_dataset_t',
    'amdsmi_fabric_telemetry_instance_t',
    'amdsmi_fabric_telemetry_item_t', 'amdsmi_fabric_telemetry_t',
    'amdsmi_fabric_type_t', 'amdsmi_first_online_core_on_cpu_socket',
    'amdsmi_free_fabric_telemetry', 'amdsmi_freq_ind_t',
    'amdsmi_freq_volt_region_t', 'amdsmi_frequencies_t',
    'amdsmi_frequency_range_t', 'amdsmi_fw_block_t',
    'amdsmi_fw_info_t', 'amdsmi_get_afids_from_cper',
    'amdsmi_get_ampp_fields', 'amdsmi_get_ampp_profiles',
    'amdsmi_get_clk_freq', 'amdsmi_get_clock_info',
    'amdsmi_get_cpu_affinity_with_scope', 'amdsmi_get_cpu_apb_status',
    'amdsmi_get_cpu_cc6_enable', 'amdsmi_get_cpu_cclk_limit',
    'amdsmi_get_cpu_core_boostlimit', 'amdsmi_get_cpu_core_ccd_power',
    'amdsmi_get_cpu_core_current_freq_limit',
    'amdsmi_get_cpu_core_eff_floor_freq_limit',
    'amdsmi_get_cpu_core_energy',
    'amdsmi_get_cpu_core_floor_freq_limit',
    'amdsmi_get_cpu_cores_per_socket',
    'amdsmi_get_cpu_current_io_bandwidth',
    'amdsmi_get_cpu_current_xgmi_bw', 'amdsmi_get_cpu_ddr_bw',
    'amdsmi_get_cpu_df_pstate_range', 'amdsmi_get_cpu_dfc_ctrl',
    'amdsmi_get_cpu_dimm_power_consumption',
    'amdsmi_get_cpu_dimm_sb_reg',
    'amdsmi_get_cpu_dimm_temp_range_and_refresh_rate',
    'amdsmi_get_cpu_dimm_thermal_sensor',
    'amdsmi_get_cpu_eff_floor_freq_limit',
    'amdsmi_get_cpu_enabled_commands', 'amdsmi_get_cpu_family',
    'amdsmi_get_cpu_fclk_mclk', 'amdsmi_get_cpu_floor_freq_limit',
    'amdsmi_get_cpu_freq_range', 'amdsmi_get_cpu_handles',
    'amdsmi_get_cpu_hsmp_driver_version',
    'amdsmi_get_cpu_hsmp_proto_ver', 'amdsmi_get_cpu_model',
    'amdsmi_get_cpu_model_name', 'amdsmi_get_cpu_pc6_enable',
    'amdsmi_get_cpu_prochot_status',
    'amdsmi_get_cpu_pwr_efficiency_mode',
    'amdsmi_get_cpu_pwr_svi_telemetry_all_rails',
    'amdsmi_get_cpu_rail_isofreq_policy', 'amdsmi_get_cpu_sdps_limit',
    'amdsmi_get_cpu_smu_fw_version',
    'amdsmi_get_cpu_socket_c0_residency',
    'amdsmi_get_cpu_socket_count',
    'amdsmi_get_cpu_socket_current_active_freq_limit',
    'amdsmi_get_cpu_socket_energy',
    'amdsmi_get_cpu_socket_freq_range',
    'amdsmi_get_cpu_socket_lclk_dpm_level',
    'amdsmi_get_cpu_socket_power', 'amdsmi_get_cpu_socket_power_cap',
    'amdsmi_get_cpu_socket_power_cap_max',
    'amdsmi_get_cpu_socket_temperature',
    'amdsmi_get_cpu_svi3_vr_controller_temp', 'amdsmi_get_cpu_tdelta',
    'amdsmi_get_cpu_xgmi_pstate_range', 'amdsmi_get_cpu_xgmi_width',
    'amdsmi_get_cpucore_handles', 'amdsmi_get_cuid_components',
    'amdsmi_get_energy_count', 'amdsmi_get_esmi_err_msg',
    'amdsmi_get_fabric_cper_entries',
    'amdsmi_get_fabric_telemetry_data', 'amdsmi_get_fw_info',
    'amdsmi_get_gpu_accelerator_partition_mem_alloc_mode',
    'amdsmi_get_gpu_accelerator_partition_profile',
    'amdsmi_get_gpu_accelerator_partition_profile_config',
    'amdsmi_get_gpu_activity', 'amdsmi_get_gpu_asic_info',
    'amdsmi_get_gpu_available_counters',
    'amdsmi_get_gpu_bad_page_info',
    'amdsmi_get_gpu_bad_page_threshold', 'amdsmi_get_gpu_bdf_id',
    'amdsmi_get_gpu_board_info', 'amdsmi_get_gpu_busy_percent',
    'amdsmi_get_gpu_cache_info', 'amdsmi_get_gpu_compute_partition',
    'amdsmi_get_gpu_compute_partition_mem_alloc_mode',
    'amdsmi_get_gpu_compute_process_gpus',
    'amdsmi_get_gpu_compute_process_info',
    'amdsmi_get_gpu_compute_process_info_by_pid',
    'amdsmi_get_gpu_cper_entries', 'amdsmi_get_gpu_cpu_links',
    'amdsmi_get_gpu_cuid_info', 'amdsmi_get_gpu_device_bdf',
    'amdsmi_get_gpu_device_cuid', 'amdsmi_get_gpu_device_uuid',
    'amdsmi_get_gpu_driver_info', 'amdsmi_get_gpu_driver_info_v2',
    'amdsmi_get_gpu_ecc_count', 'amdsmi_get_gpu_ecc_enabled',
    'amdsmi_get_gpu_ecc_status', 'amdsmi_get_gpu_enumeration_info',
    'amdsmi_get_gpu_event_notification', 'amdsmi_get_gpu_fabric_info',
    'amdsmi_get_gpu_fan_rpms', 'amdsmi_get_gpu_fan_speed',
    'amdsmi_get_gpu_fan_speed_max', 'amdsmi_get_gpu_id',
    'amdsmi_get_gpu_kfd_info', 'amdsmi_get_gpu_mem_overdrive_level',
    'amdsmi_get_gpu_memory_partition',
    'amdsmi_get_gpu_memory_partition_config',
    'amdsmi_get_gpu_memory_reserved_pages',
    'amdsmi_get_gpu_memory_total', 'amdsmi_get_gpu_memory_usage',
    'amdsmi_get_gpu_metrics_header_info',
    'amdsmi_get_gpu_metrics_info',
    'amdsmi_get_gpu_od_volt_curve_regions',
    'amdsmi_get_gpu_od_volt_info', 'amdsmi_get_gpu_overdrive_level',
    'amdsmi_get_gpu_partition_metrics_info',
    'amdsmi_get_gpu_pci_bandwidth',
    'amdsmi_get_gpu_pci_replay_counter',
    'amdsmi_get_gpu_pci_throughput', 'amdsmi_get_gpu_perf_level',
    'amdsmi_get_gpu_pm_metrics_info',
    'amdsmi_get_gpu_power_profile_presets',
    'amdsmi_get_gpu_process_isolation', 'amdsmi_get_gpu_process_list',
    'amdsmi_get_gpu_process_list_by_pid',
    'amdsmi_get_gpu_ptl_formats', 'amdsmi_get_gpu_ptl_state',
    'amdsmi_get_gpu_ras_block_features_enabled',
    'amdsmi_get_gpu_ras_feature_info',
    'amdsmi_get_gpu_reg_table_info', 'amdsmi_get_gpu_revision',
    'amdsmi_get_gpu_subsystem_id', 'amdsmi_get_gpu_subsystem_name',
    'amdsmi_get_gpu_topo_numa_affinity',
    'amdsmi_get_gpu_total_ecc_count',
    'amdsmi_get_gpu_uma_carveout_info', 'amdsmi_get_gpu_vbios_info',
    'amdsmi_get_gpu_vendor_name',
    'amdsmi_get_gpu_virtualization_mode',
    'amdsmi_get_gpu_volt_metric', 'amdsmi_get_gpu_vram_info',
    'amdsmi_get_gpu_vram_usage', 'amdsmi_get_gpu_vram_vendor',
    'amdsmi_get_gpu_xcd_counter', 'amdsmi_get_gpu_xgmi_link_status',
    'amdsmi_get_hsmp_metrics_table',
    'amdsmi_get_hsmp_metrics_table_version', 'amdsmi_get_lib_version',
    'amdsmi_get_link_metrics', 'amdsmi_get_link_topology',
    'amdsmi_get_link_topology_nearest',
    'amdsmi_get_minmax_bandwidth_between_processors',
    'amdsmi_get_nic_asic_info', 'amdsmi_get_nic_bus_info',
    'amdsmi_get_nic_capability', 'amdsmi_get_nic_device_bdf',
    'amdsmi_get_nic_driver_info', 'amdsmi_get_nic_fw_info',
    'amdsmi_get_nic_hwmon_sensors', 'amdsmi_get_nic_numa_info',
    'amdsmi_get_nic_port_ifindex', 'amdsmi_get_nic_port_info',
    'amdsmi_get_nic_port_statistics',
    'amdsmi_get_nic_processor_handles',
    'amdsmi_get_nic_rdma_dev_info',
    'amdsmi_get_nic_rdma_port_statistics', 'amdsmi_get_nic_telemetry',
    'amdsmi_get_nic_type', 'amdsmi_get_nic_vendor_statistics',
    'amdsmi_get_nic_vendor_statistics_with_scope',
    'amdsmi_get_node_handle', 'amdsmi_get_npm_balancing_mode',
    'amdsmi_get_npm_info', 'amdsmi_get_npm_supported_balancing_modes',
    'amdsmi_get_pcie_info', 'amdsmi_get_power_cap_info',
    'amdsmi_get_power_info', 'amdsmi_get_power_stabilization_info',
    'amdsmi_get_processor_count_from_handles',
    'amdsmi_get_processor_handle_from_bdf',
    'amdsmi_get_processor_handles',
    'amdsmi_get_processor_handles_by_type',
    'amdsmi_get_processor_info', 'amdsmi_get_processor_type',
    'amdsmi_get_soc_pstate', 'amdsmi_get_socket_handles',
    'amdsmi_get_socket_info', 'amdsmi_get_supported_power_cap',
    'amdsmi_get_temp_metric', 'amdsmi_get_threads_per_core',
    'amdsmi_get_tray_info', 'amdsmi_get_ttm_info',
    'amdsmi_get_utilization_count', 'amdsmi_get_vcn_busy_percent',
    'amdsmi_get_violation_status', 'amdsmi_get_xgmi_info',
    'amdsmi_get_xgmi_plpd', 'amdsmi_gpu_block_t',
    'amdsmi_gpu_cache_info_t', 'amdsmi_gpu_control_counter',
    'amdsmi_gpu_counter_group_supported', 'amdsmi_gpu_create_counter',
    'amdsmi_gpu_destroy_counter', 'amdsmi_gpu_metrics_t',
    'amdsmi_gpu_ras_policy_info_t', 'amdsmi_gpu_ras_policy_v4_0_t',
    'amdsmi_gpu_read_counter', 'amdsmi_gpu_validate_ras_eeprom',
    'amdsmi_gpu_xcp_metrics_t', 'amdsmi_gpu_xgmi_error_status',
    'amdsmi_hawk_insertion_priority_t',
    'amdsmi_hsmp_driver_version_t', 'amdsmi_hsmp_freqlimit_src_names',
    'amdsmi_hsmp_metrics_table_t', 'amdsmi_init',
    'amdsmi_init_flags_t', 'amdsmi_init_gpu_event_notification',
    'amdsmi_io_bw_encoding_t', 'amdsmi_is_P2P_accessible',
    'amdsmi_is_gpu_power_management_enabled', 'amdsmi_kfd_info_t',
    'amdsmi_link_id_bw_type_t', 'amdsmi_link_metrics_t',
    'amdsmi_link_status_t', 'amdsmi_link_topology_t',
    'amdsmi_link_type_t', 'amdsmi_memory_page_status_t',
    'amdsmi_memory_partition_config_t',
    'amdsmi_memory_partition_type_t', 'amdsmi_memory_type_t',
    'amdsmi_metric_category_t', 'amdsmi_metric_unit_t',
    'amdsmi_mm_ip_t', 'amdsmi_name_value_t', 'amdsmi_nic_asic_info_t',
    'amdsmi_nic_bus_info_t', 'amdsmi_nic_capability_bits_t',
    'amdsmi_nic_driver_info_t', 'amdsmi_nic_fw_entry_t',
    'amdsmi_nic_fw_info_t', 'amdsmi_nic_health_state_t',
    'amdsmi_nic_health_t', 'amdsmi_nic_numa_info_t',
    'amdsmi_nic_port_info_t', 'amdsmi_nic_port_split_t',
    'amdsmi_nic_port_t', 'amdsmi_nic_rdma_dev_info_t',
    'amdsmi_nic_rdma_devices_info_t', 'amdsmi_nic_rdma_port_info_t',
    'amdsmi_nic_sensor_name_t', 'amdsmi_nic_sensor_t',
    'amdsmi_nic_stat_scope_t', 'amdsmi_nic_stat_t',
    'amdsmi_nic_telemetry_t', 'amdsmi_nic_type_t',
    'amdsmi_node_handle', 'amdsmi_npm_balancing_mode_t',
    'amdsmi_npm_info_t', 'amdsmi_npm_status_t', 'amdsmi_nps_caps_t',
    'amdsmi_od_vddc_point_t', 'amdsmi_od_volt_curve_t',
    'amdsmi_od_volt_freq_data_t', 'amdsmi_p2p_capability_t',
    'amdsmi_pcie_bandwidth_t', 'amdsmi_pcie_info_t',
    'amdsmi_power_cap_info_t', 'amdsmi_power_cap_type_t',
    'amdsmi_power_info_t', 'amdsmi_power_profile_preset_masks_t',
    'amdsmi_power_profile_status_t',
    'amdsmi_power_stabilization_info_t',
    'amdsmi_power_stabilization_param_id_t',
    'amdsmi_proc_gpu_entry_t', 'amdsmi_proc_info_by_pid_t',
    'amdsmi_proc_info_t', 'amdsmi_process_handle_t',
    'amdsmi_process_info_t', 'amdsmi_processor_handle',
    'amdsmi_processor_type_t', 'amdsmi_ptl_data_format_t',
    'amdsmi_range_t', 'amdsmi_ras_err_state_t',
    'amdsmi_ras_feature_t', 'amdsmi_reg_type_t', 'amdsmi_reset_gpu',
    'amdsmi_reset_gpu_fan', 'amdsmi_reset_gpu_xgmi_error',
    'amdsmi_reset_ttm_pages_limit', 'amdsmi_retired_page_record_t',
    'amdsmi_set_clk_freq', 'amdsmi_set_cpu_cc6_enable',
    'amdsmi_set_cpu_core_boostlimit',
    'amdsmi_set_cpu_core_floor_freq_limit',
    'amdsmi_set_cpu_core_msr_floor_freq_limit',
    'amdsmi_set_cpu_df_pstate_range', 'amdsmi_set_cpu_dfc_ctrl',
    'amdsmi_set_cpu_dimm_sb_reg', 'amdsmi_set_cpu_floor_freq_limit',
    'amdsmi_set_cpu_gmi3_link_width_range',
    'amdsmi_set_cpu_msr_floor_freq_limit',
    'amdsmi_set_cpu_pc6_enable', 'amdsmi_set_cpu_pcie_link_rate',
    'amdsmi_set_cpu_pwr_efficiency_mode',
    'amdsmi_set_cpu_rail_isofreq_policy', 'amdsmi_set_cpu_sdps_limit',
    'amdsmi_set_cpu_socket_boostlimit',
    'amdsmi_set_cpu_socket_lclk_dpm_level',
    'amdsmi_set_cpu_socket_power_cap',
    'amdsmi_set_cpu_xgmi_pstate_range', 'amdsmi_set_cpu_xgmi_width',
    'amdsmi_set_gpu_accelerator_partition_mem_alloc_mode',
    'amdsmi_set_gpu_accelerator_partition_profile',
    'amdsmi_set_gpu_clk_limit', 'amdsmi_set_gpu_compute_partition',
    'amdsmi_set_gpu_compute_partition_mem_alloc_mode',
    'amdsmi_set_gpu_event_notification_mask',
    'amdsmi_set_gpu_fan_speed', 'amdsmi_set_gpu_memory_partition',
    'amdsmi_set_gpu_memory_partition_mode',
    'amdsmi_set_gpu_od_clk_info', 'amdsmi_set_gpu_od_volt_info',
    'amdsmi_set_gpu_overdrive_level', 'amdsmi_set_gpu_pci_bandwidth',
    'amdsmi_set_gpu_perf_determinism_mode',
    'amdsmi_set_gpu_perf_level', 'amdsmi_set_gpu_power_profile',
    'amdsmi_set_gpu_process_isolation', 'amdsmi_set_gpu_ptl_formats',
    'amdsmi_set_gpu_ptl_state', 'amdsmi_set_gpu_uma_carveout',
    'amdsmi_set_npm_balancing_mode', 'amdsmi_set_npm_limit',
    'amdsmi_set_power_cap', 'amdsmi_set_power_stabilization_param',
    'amdsmi_set_soc_pstate', 'amdsmi_set_ttm_pages_limit',
    'amdsmi_set_xgmi_plpd', 'amdsmi_shut_down',
    'amdsmi_smu_fw_version_t', 'amdsmi_sock_info_t',
    'amdsmi_socket_handle', 'amdsmi_status_code_to_string',
    'amdsmi_status_t', 'amdsmi_stop_gpu_event_notification',
    'amdsmi_temp_range_refresh_rate_t', 'amdsmi_temperature_metric_t',
    'amdsmi_temperature_type_t', 'amdsmi_topo_get_link_type',
    'amdsmi_topo_get_link_weight', 'amdsmi_topo_get_numa_node_number',
    'amdsmi_topo_get_p2p_status', 'amdsmi_topology_nearest_t',
    'amdsmi_tray_info_t', 'amdsmi_ttm_info_t',
    'amdsmi_uma_carveout_info_t', 'amdsmi_uma_carveout_option_t',
    'amdsmi_utilization_counter_t',
    'amdsmi_utilization_counter_type_t', 'amdsmi_vbios_info_t',
    'amdsmi_version_t', 'amdsmi_violation_status_t',
    'amdsmi_virtualization_mode_t', 'amdsmi_voltage_metric_t',
    'amdsmi_voltage_type_t', 'amdsmi_vram_info_t',
    'amdsmi_vram_type_t', 'amdsmi_vram_usage_t', 'amdsmi_xgmi_info_t',
    'amdsmi_xgmi_link_status_t', 'amdsmi_xgmi_link_status_type_t',
    'amdsmi_xgmi_status_t', 'int64_t', 'processor_type_t',
    'processor_type_t__enumvalues', 'size_t', 'struct__links',
    'struct_amd_metrics_table_header_t',
    'struct_amdsmi_accelerator_partition_profile_config_t',
    'struct_amdsmi_accelerator_partition_profile_t',
    'struct_amdsmi_accelerator_partition_resource_profile_t',
    'struct_amdsmi_ampp_field_t', 'struct_amdsmi_ampp_profile_t',
    'struct_amdsmi_apu_metrics_t', 'struct_amdsmi_asic_info_t',
    'struct_amdsmi_bdf_t_1', 'struct_amdsmi_board_info_t',
    'struct_amdsmi_clk_info_t', 'struct_amdsmi_counter_value_t',
    'struct_amdsmi_cper_guid_t', 'struct_amdsmi_cper_hdr_t',
    'struct_amdsmi_cper_timestamp_t', 'struct_amdsmi_cpu_info_t',
    'struct_amdsmi_cpu_link_t', 'struct_amdsmi_cpu_util_t',
    'struct_amdsmi_cuid_component_t', 'struct_amdsmi_cuid_info_t',
    'struct_amdsmi_ddr_bw_metrics_t', 'struct_amdsmi_dimm_power_t',
    'struct_amdsmi_dimm_thermal_t', 'struct_amdsmi_dpm_level_t',
    'struct_amdsmi_dpm_policy_entry_t', 'struct_amdsmi_dpm_policy_t',
    'struct_amdsmi_driver_info_t', 'struct_amdsmi_driver_info_v2_t',
    'struct_amdsmi_engine_usage_t',
    'struct_amdsmi_enumeration_info_t', 'struct_amdsmi_error_count_t',
    'struct_amdsmi_evt_notification_data_t',
    'struct_amdsmi_fabric_info_t', 'struct_amdsmi_fabric_info_v1_t',
    'struct_amdsmi_fabric_label_t',
    'struct_amdsmi_fabric_telemetry_dataset_t',
    'struct_amdsmi_fabric_telemetry_instance_t',
    'struct_amdsmi_fabric_telemetry_item_t',
    'struct_amdsmi_fabric_telemetry_t',
    'struct_amdsmi_freq_volt_region_t', 'struct_amdsmi_frequencies_t',
    'struct_amdsmi_frequency_range_t', 'struct_amdsmi_fw_info_t',
    'struct_amdsmi_gpu_cache_info_t', 'struct_amdsmi_gpu_metrics_t',
    'struct_amdsmi_gpu_ras_policy_info_t',
    'struct_amdsmi_gpu_ras_policy_v4_0_t',
    'struct_amdsmi_gpu_xcp_metrics_t',
    'struct_amdsmi_hsmp_driver_version_t',
    'struct_amdsmi_hsmp_metrics_table_t', 'struct_amdsmi_kfd_info_t',
    'struct_amdsmi_link_id_bw_type_t', 'struct_amdsmi_link_metrics_t',
    'struct_amdsmi_link_topology_t',
    'struct_amdsmi_memory_partition_config_t',
    'struct_amdsmi_name_value_t', 'struct_amdsmi_nic_asic_info_t',
    'struct_amdsmi_nic_bus_info_t', 'struct_amdsmi_nic_driver_info_t',
    'struct_amdsmi_nic_fw_entry_t', 'struct_amdsmi_nic_fw_info_t',
    'struct_amdsmi_nic_health_t', 'struct_amdsmi_nic_numa_info_t',
    'struct_amdsmi_nic_port_info_t', 'struct_amdsmi_nic_port_split_t',
    'struct_amdsmi_nic_port_t', 'struct_amdsmi_nic_rdma_dev_info_t',
    'struct_amdsmi_nic_rdma_devices_info_t',
    'struct_amdsmi_nic_rdma_port_info_t',
    'struct_amdsmi_nic_sensor_t', 'struct_amdsmi_nic_stat_t',
    'struct_amdsmi_nic_telemetry_t', 'struct_amdsmi_npm_info_t',
    'struct_amdsmi_od_vddc_point_t', 'struct_amdsmi_od_volt_curve_t',
    'struct_amdsmi_od_volt_freq_data_t',
    'struct_amdsmi_p2p_capability_t',
    'struct_amdsmi_pcie_bandwidth_t', 'struct_amdsmi_pcie_info_t',
    'struct_amdsmi_power_cap_info_t', 'struct_amdsmi_power_info_t',
    'struct_amdsmi_power_profile_status_t',
    'struct_amdsmi_power_stabilization_info_t',
    'struct_amdsmi_proc_gpu_entry_t',
    'struct_amdsmi_proc_gpu_entry_t_engine_usage',
    'struct_amdsmi_proc_gpu_entry_t_memory_usage',
    'struct_amdsmi_proc_info_by_pid_t', 'struct_amdsmi_proc_info_t',
    'struct_amdsmi_process_info_t', 'struct_amdsmi_range_t',
    'struct_amdsmi_ras_feature_t',
    'struct_amdsmi_retired_page_record_t',
    'struct_amdsmi_smu_fw_version_t', 'struct_amdsmi_sock_info_t',
    'struct_amdsmi_temp_range_refresh_rate_t',
    'struct_amdsmi_topology_nearest_t', 'struct_amdsmi_tray_info_t',
    'struct_amdsmi_ttm_info_t', 'struct_amdsmi_uma_carveout_info_t',
    'struct_amdsmi_uma_carveout_option_t',
    'struct_amdsmi_utilization_counter_t',
    'struct_amdsmi_vbios_info_t', 'struct_amdsmi_version_t',
    'struct_amdsmi_violation_status_t', 'struct_amdsmi_vram_info_t',
    'struct_amdsmi_vram_usage_t', 'struct_amdsmi_xgmi_info_t',
    'struct_amdsmi_xgmi_link_status_t', 'struct_bdf_',
    'struct_cache_', 'struct_engine_usage_', 'struct_fw_info_list_',
    'struct_memory_usage_', 'struct_nps_flags_', 'struct_numa_range_',
    'struct_pcie_metric_', 'struct_pcie_static_', 'struct_ras_info_',
    'struct_timespec', 'struct_valid_bits_', 'uint32_t', 'uint64_t',
    'uint8_t', 'union_amdsmi_bdf_t', 'union_amdsmi_cper_valid_bits_t',
    'union_amdsmi_nps_caps_t', 'union_fabric_info_',
    'union_policy_data_']
