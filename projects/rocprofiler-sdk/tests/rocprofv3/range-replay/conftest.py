# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

import json
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--json-input", action="store", required=True)
    parser.addoption("--passes", action="store", type=int, required=True)
    parser.addoption("--dispatches", action="store", type=int, default=3)
    parser.addoption("--unreplayed-kernel", action="store", default=None)


@pytest.fixture
def json_data(request):
    path = request.config.getoption("--json-input")
    assert os.path.isfile(path), f"missing JSON input: {path}"
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def expected_passes(request):
    return request.config.getoption("--passes")


@pytest.fixture
def expected_dispatches(request):
    return request.config.getoption("--dispatches")


@pytest.fixture
def unreplayed_kernel(request):
    return request.config.getoption("--unreplayed-kernel")
