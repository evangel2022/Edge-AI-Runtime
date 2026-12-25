#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Edge AI Runtime's C API with ONNX Runtime on identical inputs.

Conditions:
  * same ONNX file, same input array, float32, same process/hardware
  * Edge: C API, threads=1, sequential CPU backend
  * ORT: CPUExecutionProvider, intra_op=1, inter_op=1, sequential execution
  * ORT is measured twice: default graph optimizations (ENABLE_ALL) and disabled
  * identical warmup and measured repetition counts; every sample is retained
  * load and inference are timed separately

The Python loop/ctypes overhead is included in both wall-time series. Edge also
reports its internal elapsed/kernel timestamps from the C API. This is a
machine-local comparison, not a portable performance guarantee.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "tiny_mlp.onnx"
INPUT = ROOT / "models" / "tiny_mlp_input.etnf"
DTYPE_CODES = {1: "<f4", 2: "<i4", 3: "<i8", 4: "u1"}


def read_etnf(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:4] != b"ETNF":
        raise ValueError(f"{path}: bad ETNF magic")
    version, dtype_code, reserved, rank = struct.unpack_from("<HBBI", data, 4)
    if version != 1 or reserved != 0 or dtype_code not in DTYPE_CODES:
        raise ValueError(f"{path}: unsupported ETNF header")
    offset = 12
    dims = list(struct.unpack_from(f"<{rank}Q", data, offset))
    offset += 8 * rank
    (byte_len,) = struct.unpack_from("<Q", data, offset)
    offset += 8
    payload = data[offset:]
    if len(payload) != byte_len:
        raise ValueError(f"{path}: payload length mismatch")
    array = np.frombuffer(payload, dtype=DTYPE_CODES[dtype_code]).reshape(dims)
    return array.copy()


def summary(samples: list[int]) -> dict[str, Any]:
    values = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean_ns": round(float(values.mean()), 1),
        "median_ns": round(float(np.percentile(values, 50)), 1),
        "p95_ns": round(float(np.percentile(values, 95)), 1),
        "min_ns": int(values.min()),
        "max_ns": int(values.max()),
    }


class CEdgeRuntime:
    """Minimal typed ctypes binding to include/edge_runtime.h."""

    def __init__(self, dll_path: Path):
        self.lib = ctypes.CDLL(str(dll_path))
        self._bind()
        self.lib.edge_runtime_version.restype = ctypes.c_char_p
        self.lib.edge_runtime_backend_name.restype = ctypes.c_char_p
        self.lib.edge_runtime_device_name.restype = ctypes.c_char_p

    def _bind(self) -> None:
        lib = self.lib
        error_ptr = ctypes.c_void_p
        p_error = ctypes.POINTER(error_ptr)
        void_p = ctypes.c_void_p
        lib.edge_runtime_new.argtypes = [p_error]
        lib.edge_runtime_new.restype = void_p
        lib.edge_runtime_free.argtypes = [void_p]
        lib.edge_runtime_load_onnx_file.argtypes = [void_p, ctypes.c_char_p, p_error]
        lib.edge_runtime_load_onnx_file.restype = void_p
        lib.edge_model_free.argtypes = [void_p]
        lib.edge_session_new.argtypes = [
            void_p,
            void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            p_error,
        ]
        lib.edge_session_new.restype = void_p
        if hasattr(lib, "edge_session_new_ex"):
            lib.edge_session_new_ex.argtypes = [
                void_p,
                void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint32,
                p_error,
            ]
            lib.edge_session_new_ex.restype = void_p
        lib.edge_session_free.argtypes = [void_p]
        lib.edge_session_set_input.argtypes = [
            void_p,
            ctypes.c_char_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            p_error,
        ]
        lib.edge_session_set_input.restype = ctypes.c_int
        lib.edge_session_run.argtypes = [void_p, p_error]
        lib.edge_session_run.restype = void_p
        lib.edge_result_free.argtypes = [void_p]
        lib.edge_result_output_f32.argtypes = [
            void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            p_error,
        ]
        lib.edge_result_output_f32.restype = ctypes.c_int
        lib.edge_result_elapsed_ns.argtypes = [void_p]
        lib.edge_result_elapsed_ns.restype = ctypes.c_uint64
        lib.edge_result_kernel_elapsed_ns.argtypes = [void_p]
        lib.edge_result_kernel_elapsed_ns.restype = ctypes.c_uint64
        lib.edge_result_workspace_peak_bytes.argtypes = [void_p]
        lib.edge_result_workspace_peak_bytes.restype = ctypes.c_size_t
        lib.edge_result_workspace_allocations.argtypes = [void_p]
        lib.edge_result_workspace_allocations.restype = ctypes.c_uint64
        lib.edge_result_workspace_reuses.argtypes = [void_p]
        lib.edge_result_workspace_reuses.restype = ctypes.c_uint64
        lib.edge_error_free.argtypes = [void_p]
        lib.edge_error_code.argtypes = [void_p]
        lib.edge_error_code.restype = ctypes.c_char_p
        lib.edge_error_message.argtypes = [void_p]
        lib.edge_error_message.restype = ctypes.c_char_p

    def check(self, error: ctypes.c_void_p) -> None:
        if not error.value:
            return
        code = self.lib.edge_error_code(error).decode("utf-8", "replace")
        message = self.lib.edge_error_message(error).decode("utf-8", "replace")
        self.lib.edge_error_free(error)
        raise RuntimeError(f"{code}: {message}")

    def new_runtime(self) -> ctypes.c_void_p:
        error = ctypes.c_void_p()
        runtime = self.lib.edge_runtime_new(ctypes.byref(error))
        self.check(error)
        if not runtime:
            raise RuntimeError("edge_runtime_new returned null without an error")
        return runtime

    def load_model(self, runtime: ctypes.c_void_p, path: Path) -> ctypes.c_void_p:
        error = ctypes.c_void_p()
        model = self.lib.edge_runtime_load_onnx_file(
            runtime, str(path).encode("utf-8"), ctypes.byref(error)
        )
        self.check(error)
        if not model:
            raise RuntimeError("edge_runtime_load_onnx_file returned null")
        return model

    def new_session(self, runtime: ctypes.c_void_p, model: ctypes.c_void_p) -> ctypes.c_void_p:
        error = ctypes.c_void_p()
        session = self.lib.edge_session_new(
            runtime, model, ctypes.c_size_t(1), ctypes.c_size_t(0), ctypes.byref(error)
        )
        self.check(error)
        if not session:
            raise RuntimeError("edge_session_new returned null")
        return session

    def new_session_ex(
        self,
        runtime: ctypes.c_void_p,
        model: ctypes.c_void_p,
        threads: int,
        simd_mode: int,
    ) -> ctypes.c_void_p:
        if not hasattr(self.lib, "edge_session_new_ex"):
            raise RuntimeError("this DLL does not export edge_session_new_ex (expected P0 baseline)")
        error = ctypes.c_void_p()
        session = self.lib.edge_session_new_ex(
            runtime,
            model,
            ctypes.c_size_t(threads),
            ctypes.c_size_t(0),
            ctypes.c_uint32(simd_mode),
            ctypes.byref(error),
        )
        self.check(error)
        if not session:
            raise RuntimeError("edge_session_new_ex returned null")
        return session

    def set_f32_input(
        self, session: ctypes.c_void_p, name: str, array: np.ndarray
    ) -> None:
        contiguous = np.ascontiguousarray(array, dtype=np.float32)
        dtype = np.ctypeslib.as_ctypes_type(np.uint8)
        data = contiguous.ctypes.data_as(ctypes.POINTER(dtype))
        shape = (ctypes.c_uint64 * contiguous.ndim)(*contiguous.shape)
        error = ctypes.c_void_p()
        status = self.lib.edge_session_set_input(
            session,
            name.encode("utf-8"),
            ctypes.c_uint8(1),
            shape,
            ctypes.c_size_t(contiguous.ndim),
            data,
            ctypes.c_size_t(contiguous.nbytes),
            ctypes.byref(error),
        )
        self.check(error)
        if status != 0:
            raise RuntimeError(f"edge_session_set_input returned {status}")

    def result_output_f32(self, result: ctypes.c_void_p, name: str) -> np.ndarray:
        data = ctypes.POINTER(ctypes.c_float)()
        shape_ptr = ctypes.POINTER(ctypes.c_uint64)()
        rank = ctypes.c_size_t()
        length = ctypes.c_size_t()
        error = ctypes.c_void_p()
        status = self.lib.edge_result_output_f32(
            result,
            name.encode("utf-8"),
            ctypes.byref(data),
            ctypes.byref(shape_ptr),
            ctypes.byref(rank),
            ctypes.byref(length),
            ctypes.byref(error),
        )
        self.check(error)
        if status != 0:
            raise RuntimeError(f"edge_result_output_f32 returned {status}")
        shape = tuple(int(shape_ptr[index]) for index in range(rank.value))
        return np.ctypeslib.as_array(data, shape=(length.value,)).copy().reshape(shape)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int] | None:
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return None
        return {
            "working_set_bytes": int(counters.WorkingSetSize),
            "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            "peak_pagefile_bytes": int(counters.PeakPagefileUsage),
        }
    except Exception:
        return None


def make_ort_session(path: Path, optimized: bool) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if optimized
        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def bench_edge(
    binding: CEdgeRuntime, model_path: Path, x: np.ndarray, warmup: int, runs: int
) -> dict[str, Any]:
    runtime = binding.new_runtime()
    model = binding.load_model(runtime, model_path)
    session = binding.new_session(runtime, model)
    binding.set_f32_input(session, "x", x)
    for _ in range(warmup):
        error = ctypes.c_void_p()
        result = binding.lib.edge_session_run(session, ctypes.byref(error))
        binding.check(error)
        binding.lib.edge_result_free(result)
    wall_samples: list[int] = []
    elapsed_samples: list[int] = []
    kernel_samples: list[int] = []
    last_result: ctypes.c_void_p | None = None
    for _ in range(runs):
        error = ctypes.c_void_p()
        start = time.perf_counter_ns()
        result = binding.lib.edge_session_run(session, ctypes.byref(error))
        wall = time.perf_counter_ns() - start
        binding.check(error)
        if not result:
            raise RuntimeError("edge_session_run returned null")
        wall_samples.append(wall)
        elapsed_samples.append(int(binding.lib.edge_result_elapsed_ns(result)))
        kernel_samples.append(int(binding.lib.edge_result_kernel_elapsed_ns(result)))
        if last_result is not None:
            binding.lib.edge_result_free(last_result)
        last_result = result
    assert last_result is not None
    edge_output = binding.result_output_f32(last_result, "y")
    stats = {
        "workspace_peak_bytes": int(
            binding.lib.edge_result_workspace_peak_bytes(last_result)
        ),
        "last_run_allocations": int(
            binding.lib.edge_result_workspace_allocations(last_result)
        ),
        "last_run_reuses": int(binding.lib.edge_result_workspace_reuses(last_result)),
    }
    binding.lib.edge_result_free(last_result)
    binding.lib.edge_session_free(session)
    binding.lib.edge_model_free(model)
    binding.lib.edge_runtime_free(runtime)
    return {
        "wall": summary(wall_samples),
        "internal_elapsed": summary(elapsed_samples),
        "internal_kernel": summary(kernel_samples),
        "wall_samples_ns": wall_samples,
        "internal_elapsed_samples_ns": elapsed_samples,
        "internal_kernel_samples_ns": kernel_samples,
        "output": edge_output,
        "stats": stats,
    }


def bench_edge_load(
    binding: CEdgeRuntime, model_path: Path, warmup: int, samples_count: int
) -> dict[str, Any]:
    runtime = binding.new_runtime()
    for _ in range(warmup):
        model = binding.load_model(runtime, model_path)
        binding.lib.edge_model_free(model)
    load_samples: list[int] = []
    for _ in range(samples_count):
        start = time.perf_counter_ns()
        model = binding.load_model(runtime, model_path)
        load_samples.append(time.perf_counter_ns() - start)
        binding.lib.edge_model_free(model)
    model = binding.load_model(runtime, model_path)
    for _ in range(warmup):
        session = binding.new_session(runtime, model)
        binding.lib.edge_session_free(session)
    compile_samples: list[int] = []
    for _ in range(samples_count):
        start = time.perf_counter_ns()
        session = binding.new_session(runtime, model)
        compile_samples.append(time.perf_counter_ns() - start)
        binding.lib.edge_session_free(session)
    binding.lib.edge_model_free(model)
    binding.lib.edge_runtime_free(runtime)
    return {
        "model_load": summary(load_samples),
        "session_compile": summary(compile_samples),
        "model_load_samples_ns": load_samples,
        "session_compile_samples_ns": compile_samples,
    }


def bench_ort(
    model_path: Path, x: np.ndarray, warmup: int, runs: int, optimized: bool
) -> dict[str, Any]:
    session = make_ort_session(model_path, optimized)
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: x})
    samples: list[int] = []
    final_output: np.ndarray | None = None
    for _ in range(runs):
        start = time.perf_counter_ns()
        outputs = session.run(None, {input_name: x})
        samples.append(time.perf_counter_ns() - start)
        final_output = outputs[0]
    assert final_output is not None
    return {
        "wall": summary(samples),
        "wall_samples_ns": samples,
        "output": final_output,
    }


def bench_ort_session_create(
    model_path: Path, warmup: int, samples_count: int, optimized: bool
) -> dict[str, Any]:
    for _ in range(warmup):
        session = make_ort_session(model_path, optimized)
        del session
    samples: list[int] = []
    for _ in range(samples_count):
        start = time.perf_counter_ns()
        session = make_ort_session(model_path, optimized)
        samples.append(time.perf_counter_ns() - start)
        del session
    return {
        "session_create": summary(samples),
        "session_create_samples_ns": samples,
    }


def compare_outputs(edge_output: np.ndarray, ort_output: np.ndarray) -> dict[str, Any]:
    edge64 = edge_output.astype(np.float64)
    ort64 = ort_output.astype(np.float64)
    absolute = np.abs(edge64 - ort64)
    relative = absolute / np.maximum(np.abs(ort64), 1e-8)
    return {
        "shape_equal": list(edge_output.shape) == list(ort_output.shape),
        "edge_shape": list(edge_output.shape),
        "ort_shape": list(ort_output.shape),
        "max_abs_error": float(absolute.max()) if absolute.size else 0.0,
        "max_rel_error": float(relative.max()) if relative.size else 0.0,
        "atol": 1e-5,
        "rtol": 1e-5,
        "passed": bool(
            edge_output.shape == ort_output.shape
            and np.allclose(edge_output, ort_output, rtol=1e-5, atol=1e-5)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--dll", type=Path, default=ROOT / "target" / "release" / "edge_runtime_c.dll")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--load-warmup", type=int, default=3)
    parser.add_argument("--load-samples", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmarks" / "results" / "ort_comparison.json"
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1 or args.load_samples < 1 or args.load_warmup < 0:
        parser.error("invalid warmup/run counts")
    model_path = args.model.resolve()
    input_path = args.input.resolve()
    dll_path = args.dll.resolve()
    if not dll_path.exists():
        parser.error(f"C API DLL not found: {dll_path}; build with cargo build --release")

    x = read_etnf(input_path)
    if x.dtype != np.float32 or x.shape != (1, 4):
        raise ValueError(f"unexpected input fixture: {x.dtype} {x.shape}")

    binding = CEdgeRuntime(dll_path)
    memory_before = process_memory()
    edge_load = bench_edge_load(binding, model_path, args.load_warmup, args.load_samples)
    ort_load_opt = bench_ort_session_create(
        model_path, args.load_warmup, args.load_samples, True
    )
    ort_load_raw = bench_ort_session_create(
        model_path, args.load_warmup, args.load_samples, False
    )
    edge = bench_edge(binding, model_path, x, args.warmup, args.runs)
    ort_opt = bench_ort(model_path, x, args.warmup, args.runs, True)
    ort_raw = bench_ort(model_path, x, args.warmup, args.runs, False)
    correctness_opt = compare_outputs(edge["output"], ort_opt["output"])
    correctness_raw = compare_outputs(edge["output"], ort_raw["output"])
    edge.pop("output", None)
    ort_opt.pop("output", None)
    ort_raw.pop("output", None)
    memory_after = process_memory()

    result: dict[str, Any] = {
        "schema": "edge-ort-comparison-v1",
        "conditions": {
            "same_model_file": True,
            "same_input_array": True,
            "dtype": "float32",
            "edge": {
                "api": "C API (target/release/edge_runtime_c.dll)",
                "threads": 1,
                "backend": binding.lib.edge_runtime_backend_name().decode(),
                "device": binding.lib.edge_runtime_device_name().decode(),
                "graph_optimizations": "none",
                "timing_source": "Python perf_counter_ns around edge_session_run plus internal elapsed_ns/kernel_elapsed_ns",
            },
            "onnxruntime": {
                "version": ort.__version__,
                "providers": ["CPUExecutionProvider"],
                "intra_op_num_threads": 1,
                "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL",
                "variants": {
                    "optimized": "graph_optimization_level=ORT_ENABLE_ALL",
                    "unoptimized": "graph_optimization_level=ORT_DISABLE_ALL",
                },
                "timing_source": "Python perf_counter_ns around InferenceSession.run",
            },
            "warmup": args.warmup,
            "measured_runs": args.runs,
            "load_warmup": args.load_warmup,
            "load_samples": args.load_samples,
            "fairness_notes": [
                "Python call overhead is included in both wall-time series; it is not included in Edge internal timestamps.",
                "ORT default optimized session is reported separately from ORT with graph optimizations disabled.",
                "Edge model load and session compile are separate operations; ORT InferenceSession construction includes both.",
                "Only the Edge workspace pool peak is reported as Edge memory; process working set is process-wide context, not an isolated runtime measurement.",
            ],
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
            "numpy": np.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "edge_dll": str(dll_path),
            "model_path": str(model_path),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "process_memory_before": memory_before,
            "process_memory_after": memory_after,
        },
        "correctness": {"against_ort_optimized": correctness_opt, "against_ort_unoptimized": correctness_raw},
        "model_load": {
            "edge": edge_load,
            "ort_optimized": ort_load_opt,
            "ort_unoptimized": ort_load_raw,
        },
        "inference": {
            "edge": edge,
            "ort_optimized": ort_opt,
            "ort_unoptimized": ort_raw,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "correctness_optimized": correctness_opt,
        "correctness_unoptimized": correctness_raw,
        "edge_wall": edge["wall"],
        "edge_internal_kernel": edge["internal_kernel"],
        "ort_optimized_wall": ort_opt["wall"],
        "ort_unoptimized_wall": ort_raw["wall"],
        "edge_load": edge_load,
        "ort_optimized_load": ort_load_opt,
    }, indent=2))
    return 0 if correctness_opt["passed"] and correctness_raw["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
