# SPDX-License-Identifier: Apache-2.0
"""P1 ONNX extension fixtures, benchmark models, and C ABI ex-function tests."""

from __future__ import annotations

import ctypes
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from compare_ort import CEdgeRuntime, read_etnf  # noqa: E402

MANIFEST = ROOT / "models" / "p1" / "fixtures.json"
DLL = ROOT / "target" / "release" / "edge_runtime_c.dll"


class P1Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_manifest_and_all_p1_ort_references_reproduce(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.log_severity_level = 3
        self.assertGreaterEqual(len(self.manifest["models"]), 15)
        sensor = self.manifest["sensor_classifier"]
        self.assertGreaterEqual(sensor["test_accuracy"], 0.85)
        for key, model in self.manifest["models"].items():
            with self.subTest(model=key):
                path = ROOT / model["path"]
                self.assertTrue(path.is_file(), model["path"])
                session = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                feeds = {
                    entry["name"]: read_etnf(ROOT / entry["file"])
                    for entry in model["inputs"]
                }
                actual = dict(
                    zip(
                        [item.name for item in session.get_outputs()],
                        session.run(None, feeds),
                    )
                )
                for entry in model["outputs"]:
                    expected = read_etnf(ROOT / entry["file"])
                    value = actual[entry["name"]]
                    self.assertEqual(value.shape, expected.shape)
                    self.assertEqual(value.dtype, expected.dtype)
                    if np.issubdtype(expected.dtype, np.floating):
                        np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-5)
                    else:
                        np.testing.assert_array_equal(value, expected)


@unittest.skipUnless(DLL.is_file(), "release P1 C API DLL has not been built")
class P1CApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.edge = CEdgeRuntime(DLL)
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["models"]

    def test_session_ex_selects_scalar_simd_and_rejects_invalid_mode(self):
        model_info = self.manifest["bench_matmul"]
        expected = read_etnf(ROOT / model_info["outputs"][0]["file"])
        runtime = self.edge.new_runtime()
        try:
            model = self.edge.load_model(runtime, ROOT / model_info["path"])
            try:
                outputs = {}
                for label, threads, simd_mode in [
                    ("scalar_t1", 1, 1),
                    ("simd_t1", 1, 0),
                    ("simd_t4", 4, 0),
                ]:
                    session = self.edge.new_session_ex(runtime, model, threads, simd_mode)
                    try:
                        self.edge.set_f32_input(session, "A", read_etnf(ROOT / model_info["inputs"][0]["file"]))
                        error = ctypes.c_void_p()
                        result = self.edge.lib.edge_session_run(session, ctypes.byref(error))
                        self.edge.check(error)
                        try:
                            output = self.edge.result_output_f32(result, "Y")
                            outputs[label] = output
                            np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-5)
                        finally:
                            self.edge.lib.edge_result_free(result)
                    finally:
                        self.edge.lib.edge_session_free(session)
                np.testing.assert_allclose(outputs["simd_t1"], outputs["simd_t4"], rtol=1e-5, atol=1e-5)
                error = ctypes.c_void_p()
                null_session = self.edge.lib.edge_session_new_ex(
                    runtime, model, 1, 0, 9, ctypes.byref(error)
                )
                self.assertFalse(null_session)
                self.assertTrue(error.value)
                code = self.edge.lib.edge_error_code(error)
                self.assertEqual(code, b"INVALID_ARGUMENT")
                self.edge.lib.edge_error_free(error)
            finally:
                self.edge.lib.edge_model_free(model)
        finally:
            self.edge.lib.edge_runtime_free(runtime)


if __name__ == "__main__":
    unittest.main(verbosity=2)

