# SPDX-License-Identifier: Apache-2.0
"""Python integration tests for ONNX reference fixtures and the C ABI DLL."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from compare_ort import CEdgeRuntime, read_etnf  # noqa: E402

MODELS = ROOT / "models"
DLL = ROOT / "target" / "release" / "edge_runtime_c.dll"

CASES = [
    (
        "tiny_mlp.onnx",
        {"x": "tiny_mlp_input.etnf"},
        {"y": "tiny_mlp_expected.etnf"},
    ),
    (
        "tiny_mlp_v28.onnx",
        {"x": "tiny_mlp_input.etnf"},
        {"y": "tiny_mlp_v28_expected.etnf"},
    ),
    (
        "ops_showcase.onnx",
        {"a": "ops_a.etnf", "b": "ops_b.etnf"},
        {"copied": "ops_copied_expected.etnf", "probs": "ops_probs_expected.etnf"},
    ),
    (
        "constant_branch.onnx",
        {"x": "const_x.etnf"},
        {"out": "const_out_expected.etnf", "label": "const_label_expected.etnf"},
    ),
    (
        "integers.onnx",
        {"x": "ints_x.etnf", "y": "ints_y.etnf", "flags": "ints_flags.etnf"},
        {
            "out_i32": "ints_out_i32_expected.etnf",
            "out_u8": "ints_out_u8_expected.etnf",
        },
    ),
    (
        "opset13_identity.onnx",
        {"x": "opset13_input.etnf"},
        {"y": "opset13_expected.etnf"},
    ),
    (
        "i64_identity.onnx",
        {"x": "i64_input.etnf"},
        {"y": "i64_expected.etnf"},
    ),
]


def ort_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class ReferenceFixtureTests(unittest.TestCase):
    maxDiff = None

    def test_positive_fixture_manifest_and_onnx_checker(self):
        manifest = json.loads((MODELS / "fixtures.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["python"]["onnx_default_opset"], 29)
        self.assertEqual(len(manifest["models"]), 7)
        self.assertEqual(len(manifest["negative"]), 7)
        for descriptor in manifest["models"].values():
            path = ROOT / descriptor["path"]
            self.assertTrue(path.is_file(), descriptor["path"])
            model = onnx.load(str(path))
            onnx.checker.check_model(model, full_check=True)
            self.assertGreaterEqual(model.opset_import[0].version, 13)
            self.assertLessEqual(model.opset_import[0].version, 28)
            for entry in descriptor["inputs"] + descriptor["outputs"]:
                self.assertTrue((ROOT / entry["file"]).is_file(), entry["file"])

    def test_ort_reproduces_every_published_reference_output(self):
        for model_name, input_files, output_files in CASES:
            with self.subTest(model=model_name):
                session = ort_session(MODELS / model_name)
                feeds = {
                    name: read_etnf(MODELS / file_name)
                    for name, file_name in input_files.items()
                }
                actual = dict(zip([item.name for item in session.get_outputs()], session.run(None, feeds)))
                for output_name, expected_file in output_files.items():
                    expected = read_etnf(MODELS / expected_file)
                    self.assertEqual(actual[output_name].dtype, expected.dtype)
                    self.assertEqual(actual[output_name].shape, expected.shape)
                    if np.issubdtype(expected.dtype, np.floating):
                        np.testing.assert_allclose(
                            actual[output_name], expected, rtol=1e-5, atol=1e-5
                        )
                    else:
                        np.testing.assert_array_equal(actual[output_name], expected)

    def test_negative_fixtures_are_intentionally_not_all_checker_valid(self):
        # These files exist to exercise our importer, not as valid models.
        for name in [
            "dynamic_shape.onnx",
            "unsupported_abs.onnx",
            "unsupported_opset12.onnx",
            "unsupported_f64.onnx",
            "malformed_truncated.onnx",
            "malformed_bad_wire.onnx",
            "external_data.onnx",
        ]:
            self.assertTrue((MODELS / name).is_file(), name)
        # The checker accepts the structurally valid but unsupported subset cases.
        for name in ["dynamic_shape.onnx", "unsupported_abs.onnx", "unsupported_opset12.onnx", "unsupported_f64.onnx"]:
            onnx.checker.check_model(onnx.load(str(MODELS / name)))


@unittest.skipUnless(DLL.is_file(), "release C API DLL has not been built")
class CApiDllTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.edge = CEdgeRuntime(DLL)

    def test_dll_reports_version_and_cpu_backend(self):
        self.assertEqual(self.edge.lib.edge_runtime_version(), b"0.9.0")
        self.assertEqual(self.edge.lib.edge_runtime_backend_name(), b"cpu")
        self.assertEqual(self.edge.lib.edge_runtime_device_name(), b"cpu-sequential")

    def test_c_api_inference_matches_ort_and_reference_on_tiny_mlp(self):
        x = read_etnf(MODELS / "tiny_mlp_input.etnf")
        expected = read_etnf(MODELS / "tiny_mlp_expected.etnf")
        runtime = self.edge.new_runtime()
        model = self.edge.load_model(runtime, MODELS / "tiny_mlp.onnx")
        session = self.edge.new_session(runtime, model)
        try:
            self.edge.set_f32_input(session, "x", x)
            error = __import__("ctypes").c_void_p()
            result = self.edge.lib.edge_session_run(session, __import__("ctypes").byref(error))
            self.edge.check(error)
            self.assertTrue(result)
            try:
                output = self.edge.result_output_f32(result, "y")
                np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-5)
                self.assertEqual(output.dtype, np.float32)
                self.assertEqual(output.shape, (1, 3))
                ort_output = ort_session(MODELS / "tiny_mlp.onnx").run(None, {"x": x})[0]
                np.testing.assert_allclose(output, ort_output, rtol=1e-5, atol=1e-5)
            finally:
                self.edge.lib.edge_result_free(result)
        finally:
            self.edge.lib.edge_session_free(session)
            self.edge.lib.edge_model_free(model)
            self.edge.lib.edge_runtime_free(runtime)

    def test_c_api_error_has_stable_code_and_message(self):
        runtime = self.edge.new_runtime()
        try:
            with self.assertRaisesRegex(RuntimeError, r"FORMAT_ERROR.*unsupported ONNX operator 'Abs'"):
                self.edge.load_model(runtime, MODELS / "unsupported_abs.onnx")
            with self.assertRaisesRegex(RuntimeError, r"FORMAT_ERROR.*dynamic dimension 'batch'"):
                self.edge.load_model(runtime, MODELS / "dynamic_shape.onnx")
            with self.assertRaisesRegex(RuntimeError, r"IO_ERROR"):
                self.edge.load_model(runtime, MODELS / "does_not_exist.onnx")
        finally:
            self.edge.lib.edge_runtime_free(runtime)


if __name__ == "__main__":
    unittest.main(verbosity=2)
