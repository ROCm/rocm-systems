# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the ``nccl.core`` GIN custom peer array API.

``NcclGinConnectionType.CUSTOM_ARRAY`` and
``NCCLDevCommRequirements.gin_custom_peers`` feed ``ginCustomArray`` /
``ginCustomArrayCount`` of ``ncclDevCommRequirements`` through
``Communicator.create_dev_comm``. Importing ``nccl.core`` needs the compiled
bindings and hip-python, so these tests load the pieces they drive straight
from the package sources and need only the standard library (a small numpy
stand-in drives ``_materialize_gin_custom_peers``). Run with pytest or
``python3 tests/test_gin_custom_peers.py [TestCase]``.
"""

import __future__
import ast
import enum
import os
from types import SimpleNamespace
import unittest

_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nccl", "core")


def _parse(name):
    with open(os.path.join(_CORE, name)) as fh:
        return ast.parse(fh.read())


def _node(tree, kind, name):
    for node in ast.walk(tree):
        if isinstance(node, kind) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in nccl.core")


def _load(node, namespace):
    code = compile(ast.Module(body=[node], type_ignores=[]), "<nccl.core>", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return namespace[node.name]


def _fields(cls_name):
    reqs = _node(_parse("communicator.py"), ast.ClassDef, cls_name)
    return {n.target.id: n for n in reqs.body if isinstance(n, ast.AnnAssign)}


class _Array(list):
    """Just enough of ``numpy.ndarray`` for ``_materialize_gin_custom_peers``."""

    def __init__(self, data, dtype):
        super().__init__(data)
        self.dtype = dtype
        self.ndim = 2 if any(isinstance(x, (list, tuple)) for x in data) else 1
        self.size = len(data)
        self.ctypes = SimpleNamespace(data=0x12345678)


class _Np:
    int32 = "int32"
    ndarray = _Array

    @staticmethod
    def asarray(data, dtype=None):
        return _Array(data, dtype)


class GinCustomArrayTests(unittest.TestCase):
    def test_custom_array_connection_type(self):
        cls = _load(_node(_parse("typing.py"), ast.ClassDef, "NcclGinConnectionType"),
                    {"IntEnum": enum.IntEnum})
        self.assertEqual(int(cls.CUSTOM_ARRAY), 4)  # NCCL_GIN_CONNECTION_CUSTOM_ARRAY

    def test_materialize_gin_custom_peers(self):
        fn = _load(_node(_parse("communicator.py"), ast.FunctionDef,
                         "_materialize_gin_custom_peers"),
                   {"_np": _Np, "Sequence": list})
        self.assertIsNone(fn(None))
        self.assertIsNone(fn([]))
        arr = fn((5, 1, 3))
        self.assertEqual((arr.dtype, list(arr)), ("int32", [5, 1, 3]))
        with self.assertRaises(ValueError):
            fn([[0, 1], [2, 3]])

    def test_requirements_expose_gin_custom_peers(self):
        default = _fields("NCCLDevCommRequirements").get("gin_custom_peers")
        self.assertIsNotNone(default, "NCCLDevCommRequirements lacks gin_custom_peers")
        self.assertIsInstance(default.value, ast.Constant)
        self.assertIsNone(default.value.value)

    def test_create_dev_comm_sets_custom_array(self):
        for peers, pointer, count in (((5, 1, 3), 0x12345678, 3), (None, 0, 0), ([], 0, 0)):
            with self.subTest(peers=peers):
                self._check_create_dev_comm("CUSTOM_ARRAY", peers, pointer, count)

    def test_create_dev_comm_other_connection_leaves_custom_array_unchanged(self):
        self._check_create_dev_comm("CUSTOM_STRIDE", [[0, 1]], 71, 9)

    def test_create_dev_comm_rejects_multidimensional_custom_array(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            self._check_create_dev_comm("CUSTOM_ARRAY", [[0, 1]], 0, 0)

    def _check_create_dev_comm(self, connection, peers, pointer, count):
        connection_type = _load(_node(_parse("typing.py"), ast.ClassDef, "NcclGinConnectionType"),
                                {"IntEnum": enum.IntEnum})
        materialize = _load(_node(_parse("communicator.py"), ast.FunctionDef,
                                  "_materialize_gin_custom_peers"), {"_np": _Np})
        lowpp = SimpleNamespace(gin_custom_array=71, gin_custom_array_count=9)
        requirements = SimpleNamespace(
            gin_connection_type=connection_type[connection], gin_custom_peers=peers,
            teams=None, resources=None, _to_lowpp=lambda: lowpp,
        )
        communicator = SimpleNamespace(_comm=object(), _resources=[], _check_valid=lambda name: None)
        calls = []
        resource = object()

        def allocate(comm, reqs, multimem, handles):
            self.assertIs(comm, communicator._comm)
            self.assertIs(reqs, lowpp)
            self.assertEqual((reqs.gin_custom_array, reqs.gin_custom_array_count), (pointer, count))
            self.assertIsNone(multimem)
            self.assertIsNone(handles)
            calls.append(reqs)
            return resource

        create = _load(_node(_parse("communicator.py"), ast.FunctionDef, "create_dev_comm"), {
            "NcclGinConnectionType": connection_type,
            "_materialize_gin_custom_peers": materialize,
            "DevCommResource": allocate,
        })
        self.assertIs(create(communicator, requirements), resource)
        self.assertEqual(calls, [lowpp])
        self.assertEqual(communicator._resources, [resource])


class ControlGinCustomStrideTests(unittest.TestCase):
    def test_control_custom_stride_connection_type(self):
        cls = _load(_node(_parse("typing.py"), ast.ClassDef, "NcclGinConnectionType"),
                    {"IntEnum": enum.IntEnum})
        self.assertEqual(int(cls.CUSTOM_STRIDE), 3)
        self.assertIn("gin_custom_stride", _fields("NCCLDevCommRequirements"))
        _node(_parse("communicator.py"), ast.FunctionDef, "create_dev_comm")


if __name__ == "__main__":
    unittest.main()
