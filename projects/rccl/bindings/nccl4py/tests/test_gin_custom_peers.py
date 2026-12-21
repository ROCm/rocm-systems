# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the ``nccl.core`` GIN custom peer array API.

``NcclGinConnectionType.CUSTOM_ARRAY`` and
``NCCLDevCommRequirements.gin_custom_peers`` feed ``ginCustomArray`` /
``ginCustomArrayCount`` of ``ncclDevCommRequirements`` through
``Communicator.create_dev_comm``. Importing ``nccl.core`` needs the compiled
bindings and hip-python, so these tests load the pieces they drive straight
from the package sources and use real NumPy arrays with a fake resource
allocator. No compiled bindings or HIP runtime are needed. Run with pytest or
``python3 tests/test_gin_custom_peers.py [TestCase]``.
"""

import __future__
import ast
import ctypes
import enum
import os
from types import SimpleNamespace
import unittest

import numpy as np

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


def _materialize(peers):
    materialize = _load(_node(_parse("communicator.py"), ast.FunctionDef,
                              "_materialize_gin_custom_peers"), {"_np": np})
    return materialize(peers)


class GinCustomArrayTests(unittest.TestCase):
    def test_custom_array_connection_type(self):
        cls = _load(_node(_parse("typing.py"), ast.ClassDef, "NcclGinConnectionType"),
                    {"IntEnum": enum.IntEnum})
        self.assertEqual(int(cls.CUSTOM_ARRAY), 4)  # NCCL_GIN_CONNECTION_CUSTOM_ARRAY

    def test_materialize_gin_custom_peers(self):
        self.assertIsNone(_materialize(None))
        self.assertIsNone(_materialize([]))
        self.assertIsNone(_materialize(np.array([], dtype=np.int32)))
        for peers in ((5, 1, 3), np.array([5, 1, 3], dtype=">i4")):
            with self.subTest(peers=peers):
                array = _materialize(peers)
                self.assertEqual(array.dtype, np.dtype(np.int32))
                self.assertEqual(array.tolist(), [5, 1, 3])
        for peers in (1, [[0, 1], [2, 3]], np.empty((0, 2), dtype=np.int32)):
            with self.subTest(peers=peers):
                with self.assertRaisesRegex(ValueError, "one-dimensional"):
                    _materialize(peers)

    def test_strided_peers_reach_allocator_in_logical_order(self):
        forward = np.array([0, 3, 1, 3, 2], dtype=np.int32)[::2]
        reverse = np.array([2, 1, 0], dtype=np.int32)[::-1]
        for peers in (forward, reverse):
            for writable in (True, False):
                with self.subTest(stride=peers.strides, writable=writable):
                    peers.flags.writeable = writable
                    self.assertFalse(peers.flags.c_contiguous)
                    array = _materialize(peers)
                    self.assertTrue(array.flags.c_contiguous)
                    self.assertTrue(array.flags.aligned)
                    self.assertEqual(array.dtype, np.dtype(np.int32))
                    self.assertEqual(array.tolist(), [0, 1, 2])
                    self._check_create_dev_comm("CUSTOM_ARRAY", peers, [0, 1, 2])
                    self.assertEqual(peers.tolist(), [0, 1, 2])

    def test_unaligned_peers_reach_allocator_in_aligned_storage(self):
        peers = np.ndarray((3,), dtype=np.int32, buffer=bytearray(13), offset=1)
        peers[:] = [0, 1, 2]
        self.assertTrue(peers.flags.c_contiguous)
        self.assertFalse(peers.flags.aligned)
        array = _materialize(peers)
        self.assertTrue(array.flags.c_contiguous)
        self.assertTrue(array.flags.aligned)
        self.assertEqual(array.tolist(), [0, 1, 2])
        self._check_create_dev_comm("CUSTOM_ARRAY", peers, [0, 1, 2])

    def test_requirements_expose_gin_custom_peers(self):
        default = _fields("NCCLDevCommRequirements").get("gin_custom_peers")
        self.assertIsNotNone(default, "NCCLDevCommRequirements lacks gin_custom_peers")
        self.assertIsInstance(default.value, ast.Constant)
        self.assertIsNone(default.value.value)

    def test_create_dev_comm_sets_custom_array(self):
        for peers, expected in (((5, 1, 3), [5, 1, 3]), (None, []), ([], [])):
            with self.subTest(peers=peers):
                self._check_create_dev_comm("CUSTOM_ARRAY", peers, expected)

    def test_create_dev_comm_other_connection_leaves_custom_array_unchanged(self):
        self._check_create_dev_comm("CUSTOM_STRIDE", [[0, 1]])

    def test_create_dev_comm_rejects_multidimensional_custom_array(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            self._check_create_dev_comm("CUSTOM_ARRAY", [[0, 1]])

    def _check_create_dev_comm(self, connection, peers, expected=None):
        connection_type = _load(_node(_parse("typing.py"), ast.ClassDef, "NcclGinConnectionType"),
                                {"IntEnum": enum.IntEnum})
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
            if connection != "CUSTOM_ARRAY":
                self.assertEqual((reqs.gin_custom_array, reqs.gin_custom_array_count), (71, 9))
            elif not expected:
                self.assertEqual((reqs.gin_custom_array, reqs.gin_custom_array_count), (0, 0))
            else:
                self.assertEqual(reqs.gin_custom_array_count, len(expected))
                self.assertNotEqual(reqs.gin_custom_array, 0)
                self.assertEqual(reqs.gin_custom_array % ctypes.alignment(ctypes.c_int32), 0)
                native_peers = (ctypes.c_int32 * len(expected)).from_address(reqs.gin_custom_array)
                self.assertEqual(list(native_peers), expected)
            self.assertIsNone(multimem)
            self.assertIsNone(handles)
            calls.append(reqs)
            return resource

        create = _load(_node(_parse("communicator.py"), ast.FunctionDef, "create_dev_comm"), {
            "NcclGinConnectionType": connection_type,
            "_materialize_gin_custom_peers": _materialize,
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
