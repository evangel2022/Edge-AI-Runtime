# SPDX-License-Identifier: Apache-2.0
"""Tests for the optional standalone C11 kernel library."""

from __future__ import annotations

import ctypes
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DLL = ROOT / "build" / "c-kernels" / "edge_c_kernels.dll"

FloatPointer = ctypes.POINTER(ctypes.c_float)


@unittest.skipUnless(DLL.is_file(), "optional C kernel DLL has not been built")
class CKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(str(DLL))
        cls.lib.edge_c_kernels_version.restype = ctypes.c_char_p
        for name in ["edge_c_add_f32", "edge_c_mul_f32"]:
            function = getattr(cls.lib, name)
            function.argtypes = [FloatPointer, FloatPointer, FloatPointer, ctypes.c_size_t]
            function.restype = ctypes.c_int
        cls.lib.edge_c_relu_f32.argtypes = [FloatPointer, FloatPointer, ctypes.c_size_t]
        cls.lib.edge_c_relu_f32.restype = ctypes.c_int

    @staticmethod
    def ptr(array: np.ndarray):
        return array.ctypes.data_as(FloatPointer)

    def test_version(self):
        self.assertEqual(self.lib.edge_c_kernels_version(), b"0.1.0")

    def test_add_mul_relu_match_numpy_on_random_and_special_values(self):
        rng = np.random.default_rng(8128)
        left = rng.normal(0.0, 3.0, 4097).astype(np.float32)
        right = rng.normal(0.0, 2.0, 4097).astype(np.float32)
        left[0] = f32_max = np.finfo(np.float32).max
        right[0] = f32_max  # both addition and multiplication overflow to +inf
        left[1], right[1] = np.float32(np.inf), np.float32(0.0)  # inf * 0 = nan
        left[2], right[2] = np.float32(np.nan), np.float32(1.0)
        left[3], right[3] = np.float32(-0.0), np.float32(0.0)
        with np.errstate(all="ignore"):
            expectations = [
                (self.lib.edge_c_add_f32, left + right),
                (self.lib.edge_c_mul_f32, left * right),
            ]
        for function, expected in expectations:
            output = np.full_like(left, np.nan)
            self.assertEqual(function(self.ptr(left), self.ptr(right), self.ptr(output), left.size), 0)
            np.testing.assert_allclose(output, expected, rtol=0.0, atol=0.0, equal_nan=True)

        relu_input = np.array(
            [-3.0, -0.0, 0.0, 2.5, np.nan, np.inf, -np.inf], dtype=np.float32
        )
        relu_output = np.full_like(relu_input, np.nan)
        self.assertEqual(
            self.lib.edge_c_relu_f32(self.ptr(relu_input), self.ptr(relu_output), relu_input.size),
            0,
        )
        expected = np.array([0.0, 0.0, 0.0, 2.5, 0.0, np.inf, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(relu_output.view(np.uint32), expected.view(np.uint32))

    def test_aliasing_empty_and_invalid_arguments(self):
        values = np.array([1.5, -2.0, 3.0, 0.0], dtype=np.float32)
        output = values.copy()
        self.assertEqual(
            self.lib.edge_c_add_f32(self.ptr(values), self.ptr(values), self.ptr(output), values.size),
            0,
        )
        np.testing.assert_array_equal(output, values * 2)
        self.assertEqual(
            self.lib.edge_c_mul_f32(self.ptr(values), self.ptr(values), self.ptr(values), values.size),
            0,
        )
        np.testing.assert_array_equal(values, np.array([1.5, -2.0, 3.0, 0.0], dtype=np.float32) ** 2)
        null = ctypes.cast(0, FloatPointer)
        self.assertEqual(self.lib.edge_c_add_f32(null, null, null, 0), 0)
        self.assertEqual(self.lib.edge_c_mul_f32(null, null, null, 0), 0)
        self.assertEqual(self.lib.edge_c_relu_f32(null, null, 0), 0)
        self.assertEqual(self.lib.edge_c_add_f32(null, self.ptr(values), self.ptr(output), 1), -1)
        self.assertEqual(self.lib.edge_c_mul_f32(self.ptr(values), null, self.ptr(output), 1), -1)
        self.assertEqual(self.lib.edge_c_relu_f32(self.ptr(values), null, 1), -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
