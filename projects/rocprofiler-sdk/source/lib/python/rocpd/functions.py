#!/usr/bin/env python3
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


import math
import sqlite3

__all__ = [
    "StdDevSamp",
    "check_function_availability",
    "create",
    "sqrt",
    "supported_functions",
]


def supported_functions():
    # tuple of supported functions
    return ("STDDEV_SAMP", "SQRT")


def check_function_availability(connection, function_name):
    """
    Check if a given SQL function is available in the SQLite database connection.

    This function first attempts to use the modern SQLite pragma_function_list (available in SQLite 3.30.0+)
    to check for the existence of the specified function. If this approach fails (e.g., on older SQLite versions),
    it falls back to attempting to execute the function directly in a simple query. If both checks fail,
    the function is considered unavailable.

    Args:
        connection: The SQLite database connection object.
        function_name (str): The name of the SQL function to check.

    Returns:
        bool: True if the function is available, False otherwise.
    """
    cursor = connection.cursor()

    try:
        # Try the modern approach first (SQLite 3.30.0+)
        cursor.execute(
            "SELECT EXISTS(SELECT 1 FROM pragma_function_list WHERE name=?)",
            (function_name,),
        )
        result = cursor.fetchone()[0]
        return bool(result)
    except Exception:
        # Fallback for older SQLite versions (Workaround for RHEL 8)
        # Try to execute a simple query using the function to see if it exists
        try:
            cursor.execute(f"SELECT {function_name}(1)")
            return True
        except Exception:
            return False


# Scalar function for use with sqlite3 when SQLite is built without math functions
def sqrt(x):
    if x is not None and isinstance(x, (int, float)) and x >= 0:
        return math.sqrt(x)
    return None


# Aggregate class for use with sqlite3
class StdDevSamp:

    def __init__(self):
        self.values = []

    def step(self, value):
        if value is not None:
            self.values.append(value)

    def finalize(self):
        return StdDevSamp.stddev_samp(self.values)

    # Standard deviation function (sample stddev, i.e., n-1 in denominator)
    @staticmethod
    def stddev_samp(values):
        n = len(values)
        if n < 2:
            return None
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / (n - 1)
        return math.sqrt(variance)


def create(connection: sqlite3.Connection, functions=None):

    if functions is None:
        functions = list(supported_functions())

    unsupported = [itr for itr in functions if itr not in supported_functions()]

    if unsupported:
        raise RuntimeError(
            f"rocpd does not support creating SQLite3 functions for {unsupported}"
        )

    if "STDDEV_SAMP" in functions:
        connection.create_aggregate("STDDEV_SAMP", 1, StdDevSamp)

    # pragma_function_list reports lower-case names
    if "SQRT" in functions and not check_function_availability(connection, "sqrt"):
        connection.create_function("SQRT", 1, sqrt)
