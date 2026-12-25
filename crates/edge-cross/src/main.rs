// SPDX-License-Identifier: Apache-2.0
//! P2-CONTINUE cross-architecture validation binary.
//!
//! Runs the same deterministic functional suite, special-value kernel checks,
//! MemoryBudget checks and optional benchmark on every target, emitting JSON
//! that host-side tooling compares across x86-64, ARM64 and RISC-V.

use edge_backend_cpu::{detect_platform_features, CpuBackend, SimdMode};
use edge_core::{DType, Error, MemoryBudget, Result, Shape, Tensor};
use edge_engine::{Backend, KernelContext};
use edge_ops::Attributes;
use edge_runtime::{read_tensor_file, ExecutionOptions, Runtime, Session};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct Fixture {
    key: &'static str,
    model: &'static str,
    inputs: &'static [(&'static str, &'static str)],
    outputs: &'static [(&'static str, &'static str)],
    record: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        key: "tiny_mlp",
        model: "models/tiny_mlp.onnx",
        inputs: &[("x", "models/tiny_mlp_input.etnf")],
        outputs: &[("y", "models/tiny_mlp_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "reshape_transpose",
        model: "models/p1/p1_reshape_transpose.onnx",
        inputs: &[("x", "models/p1/p1_reshape_x.etnf")],
        outputs: &[
            (
                "transposed",
                "models/p1/reshape_transpose_transposed_expected.etnf",
            ),
            (
                "reshaped",
                "models/p1/reshape_transpose_reshaped_expected.etnf",
            ),
            ("flat", "models/p1/reshape_transpose_flat_expected.etnf"),
        ],
        record: true,
    },
    Fixture {
        key: "concat",
        model: "models/p1/p1_concat.onnx",
        inputs: &[
            ("a", "models/p1/p1_concat_a.etnf"),
            ("b", "models/p1/p1_concat_b.etnf"),
            ("c", "models/p1/p1_concat_c.etnf"),
        ],
        outputs: &[("joined", "models/p1/concat_joined_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "gemm_pool",
        model: "models/p1/p1_gemm_pool.onnx",
        inputs: &[("images", "models/p1/p1_images.etnf")],
        outputs: &[
            ("pooled", "models/p1/gemm_pool_pooled_expected.etnf"),
            ("probs", "models/p1/gemm_pool_probs_expected.etnf"),
        ],
        record: true,
    },
    Fixture {
        key: "gemm_transposed",
        model: "models/p1/p1_gemm_transposed.onnx",
        inputs: &[("x", "models/p1/p1_gemm_x.etnf")],
        outputs: &[("y", "models/p1/gemm_transposed_y_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "reduce_mean_attr",
        model: "models/p1/p1_reduce_mean_attr.onnx",
        inputs: &[("x", "models/p1/p1_reduce_x.etnf")],
        outputs: &[("y", "models/p1/reduce_mean_attr_y_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "reduce_mean_input",
        model: "models/p1/p1_reduce_mean_input.onnx",
        inputs: &[("x", "models/p1/p1_reduce_x.etnf")],
        outputs: &[("y", "models/p1/reduce_mean_input_y_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "bench_medium_mlp",
        model: "models/p1/p1_bench_medium_mlp.onnx",
        inputs: &[("x", "models/p1/p1_bench_medium_mlp_x.etnf")],
        outputs: &[("y", "models/p1/bench_medium_mlp_y_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_matmul",
        model: "models/p1/p1_bench_matmul.onnx",
        inputs: &[("A", "models/p1/p1_bench_matmul_a.etnf")],
        outputs: &[("Y", "models/p1/bench_matmul_Y_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_matmul_large",
        model: "models/p1/p1_bench_matmul_large.onnx",
        inputs: &[("A", "models/p1/p1_bench_matmul_large_a.etnf")],
        outputs: &[("Y", "models/p1/bench_matmul_large_Y_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_multi_op",
        model: "models/p1/p1_bench_multi_op.onnx",
        inputs: &[("x", "models/p1/p1_bench_multi_op_x.etnf")],
        outputs: &[("y", "models/p1/bench_multi_op_y_expected.etnf")],
        record: true,
    },
    Fixture {
        key: "sensor_classifier",
        model: "models/p1/p1_sensor_classifier.onnx",
        inputs: &[("x", "models/p1/p1_bench_sensor_x.etnf")],
        outputs: &[("probs", "models/p1/sensor_classifier_probs_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_add",
        model: "models/p1/p1_bench_add.onnx",
        inputs: &[
            ("x", "models/p1/p1_bench_elem_x.etnf"),
            ("y", "models/p1/p1_bench_elem_y.etnf"),
        ],
        outputs: &[("z", "models/p1/bench_add_z_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_mul",
        model: "models/p1/p1_bench_mul.onnx",
        inputs: &[
            ("x", "models/p1/p1_bench_elem_x.etnf"),
            ("y", "models/p1/p1_bench_elem_y.etnf"),
        ],
        outputs: &[("z", "models/p1/bench_mul_z_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_relu",
        model: "models/p1/p1_bench_relu.onnx",
        inputs: &[("x", "models/p1/p1_bench_elem_x.etnf")],
        outputs: &[("y", "models/p1/bench_relu_y_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_sigmoid",
        model: "models/p1/p1_bench_sigmoid.onnx",
        inputs: &[("x", "models/p1/p1_bench_elem_x.etnf")],
        outputs: &[("y", "models/p1/bench_sigmoid_y_expected.etnf")],
        record: false,
    },
    Fixture {
        key: "bench_softmax",
        model: "models/p1/p1_bench_softmax.onnx",
        inputs: &[("x", "models/p1/p1_bench_softmax_x.etnf")],
        outputs: &[("y", "models/p1/bench_softmax_y_expected.etnf")],
        record: false,
    },
];

const BENCH_CASES: &[(&str, usize)] = &[
    ("tiny_mlp", 200),
    ("bench_medium_mlp", 20),
    ("bench_matmul", 10),
    ("bench_matmul_large", 1),
    ("bench_multi_op", 30),
    ("sensor_classifier", 30),
    ("bench_add", 10),
    ("bench_mul", 10),
    ("bench_relu", 20),
    ("bench_sigmoid", 5),
    ("bench_softmax", 10),
];

const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-5;

fn esc(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn json_f32(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.9}")
    } else {
        "null".into()
    }
}

fn json_array(values: &[f32]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|v| json_f32(*v))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn load_fixture_inputs(root: &Path, fixture: &Fixture) -> Result<BTreeMap<String, Tensor>> {
    let mut inputs = BTreeMap::new();
    for (name, relative) in fixture.inputs {
        inputs.insert((*name).to_string(), read_tensor_file(root.join(relative))?);
    }
    Ok(inputs)
}

struct ModeResult {
    json: String,
    passed: bool,
}

fn run_fixture_mode(
    root: &Path,
    fixture: &Fixture,
    mode: SimdMode,
    runtime: &Runtime,
) -> ModeResult {
    let started = Instant::now();
    let inputs = match load_fixture_inputs(root, fixture) {
        Ok(value) => value,
        Err(error) => {
            return ModeResult {
                json: format!(
                    "{{\"passed\":false,\"error\":\"input load: {}\"}}",
                    esc(&error.to_string())
                ),
                passed: false,
            }
        }
    };
    let model = match runtime.load_onnx_file(root.join(fixture.model)) {
        Ok(value) => value,
        Err(error) => {
            return ModeResult {
                json: format!(
                    "{{\"passed\":false,\"error\":\"model load: {}\"}}",
                    esc(&error.to_string())
                ),
                passed: false,
            }
        }
    };
    let mut session =
        match runtime.create_session_with_simd(&model, ExecutionOptions::default(), mode) {
            Ok(value) => value,
            Err(error) => {
                return ModeResult {
                    json: format!(
                        "{{\"passed\":false,\"error\":\"session: {}\"}}",
                        esc(&error.to_string())
                    ),
                    passed: false,
                }
            }
        };
    let result = match session.run_named(&inputs) {
        Ok(value) => value,
        Err(error) => {
            return ModeResult {
                json: format!(
                    "{{\"passed\":false,\"error\":\"run: {}\"}}",
                    esc(&error.to_string())
                ),
                passed: false,
            }
        }
    };
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut passed = true;
    let mut output_pairs: Vec<(String, Vec<f32>)> = Vec::new();
    for (name, relative) in fixture.outputs {
        let expected = match read_tensor_file(root.join(relative)) {
            Ok(value) => value,
            Err(error) => {
                return ModeResult {
                    json: format!(
                        "{{\"passed\":false,\"error\":\"expected load: {}\"}}",
                        esc(&error.to_string())
                    ),
                    passed: false,
                }
            }
        };
        let Some(actual) = result.output(name) else {
            passed = false;
            continue;
        };
        if actual.dtype() != expected.dtype() || actual.shape() != expected.shape() {
            passed = false;
            continue;
        }
        if actual.dtype() != DType::F32 {
            passed = false;
            continue;
        }
        let a = actual.as_f32().unwrap();
        let e = expected.as_f32().unwrap();
        for (x, y) in a.iter().zip(e) {
            let error = (*x as f64 - *y as f64).abs();
            max_abs = max_abs.max(error);
            max_rel = max_rel.max(error / ((*y as f64).abs().max(1e-8)));
            if error > ATOL + RTOL * (*y as f64).abs() {
                passed = false;
            }
        }
        if fixture.record {
            output_pairs.push(((*name).to_string(), a.to_vec()));
        }
    }
    let mut fields = vec![
        format!("\"passed\":{passed}"),
        format!("\"max_abs\":{max_abs:.9}"),
        format!("\"max_rel\":{max_rel:.9}"),
        format!("\"nodes_executed\":{}", result.stats().nodes_executed),
        format!(
            "\"workspace_peak_bytes\":{}",
            result.stats().workspace.peak_in_use_bytes
        ),
        format!(
            "\"in_use_bytes_at_end\":{}",
            result.stats().workspace.in_use_bytes_at_end
        ),
        format!("\"elapsed_ns\":{}", result.stats().total_elapsed_ns),
        format!("\"wall_ns\":{}", started.elapsed().as_nanos()),
    ];
    if fixture.record {
        fields.push(format!(
            "\"outputs\":{{{}}}",
            output_pairs
                .iter()
                .map(|(name, values)| format!("\"{}\":{}", esc(name), json_array(values)))
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    ModeResult {
        json: format!("{{{}}}", fields.join(",")),
        passed,
    }
}

fn run_kernel(
    backend: &CpuBackend,
    op: &str,
    inputs: Vec<Tensor>,
    output_shape: Shape,
) -> Result<Tensor> {
    let kernel = backend
        .kernels()
        .get(op)
        .ok_or_else(|| Error::Internal(format!("missing kernel {op}")))?
        .clone();
    let inputs: Vec<Arc<Tensor>> = inputs.into_iter().map(Arc::new).collect();
    let mut outputs = vec![Tensor::zeros(output_shape, DType::F32)?];
    let attributes = Attributes::new();
    let context = KernelContext {
        node_name: "special",
        op_type: op,
        attributes: &attributes,
    };
    kernel.execute(&context, &inputs, &mut outputs)?;
    Ok(outputs.remove(0))
}

fn same_float(actual: f32, expected: f32) -> bool {
    if actual.is_nan() && expected.is_nan() {
        true
    } else {
        actual.to_bits() == expected.to_bits()
    }
}

fn special_checks() -> (bool, String) {
    let values: Vec<f32> = vec![
        -1000.0,
        -87.5,
        -20.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        20.0,
        1000.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let other: Vec<f32> = vec![
        2.0, -1.0, 0.5, 3.0, 0.0, -0.0, -2.0, 4.0, 0.25, 1.0, -1.0, 2.0,
    ];
    let input = Tensor::from_f32(Shape::new([12]).unwrap(), &values).unwrap();
    let rhs = Tensor::from_f32(Shape::new([12]).unwrap(), &other).unwrap();
    let auto = CpuBackend::new().unwrap();
    let scalar = CpuBackend::with_simd_mode(SimdMode::Scalar).unwrap();
    let mut report = Vec::new();
    let mut all = true;
    // ReLU: NaN and non-positive -> +0, +Inf preserved, -Inf -> +0.
    let relu_expected: Vec<f32> = values
        .iter()
        .map(|v| if *v > 0.0 { *v } else { 0.0 })
        .collect();
    let relu_auto = run_kernel(
        &auto,
        "ReLU",
        vec![input.clone()],
        Shape::new([12]).unwrap(),
    )
    .unwrap();
    let relu_scalar = run_kernel(
        &scalar,
        "ReLU",
        vec![input.clone()],
        Shape::new([12]).unwrap(),
    )
    .unwrap();
    let relu_ok = relu_auto
        .as_f32()
        .unwrap()
        .iter()
        .zip(&relu_expected)
        .all(|(a, e)| same_float(*a, *e))
        && relu_scalar
            .as_f32()
            .unwrap()
            .iter()
            .zip(&relu_expected)
            .all(|(a, e)| same_float(*a, *e));
    all &= relu_ok;
    report.push(format!(
        "\"relu\":{{\"passed\":{relu_ok},\"nan_to_zero\":{},\"inf_preserved\":{}}}",
        relu_auto.as_f32().unwrap()[11].to_bits() == 0.0f32.to_bits(),
        relu_auto.as_f32().unwrap()[9] == f32::INFINITY
    ));
    // Add / Mul with NaN/Inf/signed zero: compare Auto vs Scalar independently.
    for op in ["Add", "Mul"] {
        let a = run_kernel(
            &auto,
            op,
            vec![input.clone(), rhs.clone()],
            Shape::new([12]).unwrap(),
        )
        .unwrap();
        let s = run_kernel(
            &scalar,
            op,
            vec![input.clone(), rhs.clone()],
            Shape::new([12]).unwrap(),
        )
        .unwrap();
        let ok = a
            .as_f32()
            .unwrap()
            .iter()
            .zip(s.as_f32().unwrap())
            .all(|(x, y)| same_float(*x, *y));
        all &= ok;
        report.push(format!(
            "\"{op}\":{{\"passed\":{ok},\"auto_vs_scalar_bit_equal\":{ok}}}"
        ));
    }
    (all, format!("{{{}}}", report.join(",")))
}

fn memory_checks(root: &Path) -> (bool, String) {
    let budget = MemoryBudget::embedded_small();
    let runtime = match Runtime::with_memory_budget(budget.clone()) {
        Ok(value) => value,
        Err(error) => {
            return (
                false,
                format!(
                    "{{\"passed\":false,\"error\":\"{}\"}}",
                    esc(&error.to_string())
                ),
            )
        }
    };
    let model = match runtime.load_onnx_file(root.join("models/tiny_mlp.onnx")) {
        Ok(value) => value,
        Err(error) => {
            return (
                false,
                format!(
                    "{{\"passed\":false,\"error\":\"{}\"}}",
                    esc(&error.to_string())
                ),
            )
        }
    };
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        read_tensor_file(root.join("models/tiny_mlp_input.etnf")).unwrap(),
    );
    let mut session = runtime
        .create_session(&model, ExecutionOptions::default())
        .unwrap();
    let result = session.run_named(&inputs).unwrap();
    let report = session.memory_report(&inputs, &result);
    let tiny_budget = MemoryBudget {
        workspace_limit_bytes: 1,
        ..budget
    };
    let failing_runtime = Runtime::with_memory_budget(tiny_budget).unwrap();
    let failing_model = failing_runtime
        .load_onnx_file(root.join("models/tiny_mlp.onnx"))
        .unwrap();
    let mut failing = failing_runtime
        .create_session(&failing_model, ExecutionOptions::default())
        .unwrap();
    let error = failing.run_named(&inputs).unwrap_err();
    let error_ok = matches!(error, Error::Execution { .. } | Error::OutOfMemory { .. });
    let in_use = failing.pool_stats().in_use_bytes;
    let passed = report.workspace_peak_in_use_bytes > 0
        && report.workspace_configured_limit_bytes == 2 * 1024 * 1024
        && report.model_constant_bytes > 0
        && report.output_bytes > 0
        && error_ok
        && in_use == 0;
    (
        passed,
        format!(
            "{{\"passed\":{passed},\"model_constant_bytes\":{},\"input_bytes\":{},\"output_bytes\":{},\"workspace_peak_in_use_bytes\":{},\"workspace_reserved_bytes\":{},\"workspace_configured_limit_bytes\":{},\"worker_threads\":{},\"estimated_worker_stack_bytes\":{},\"observed_peak_with_worker_stacks_bytes\":{},\"workspace_limit_error\":{error_ok},\"in_use_after_error\":{in_use},\"error\":\"{}\"}}",
            report.model_constant_bytes, report.input_bytes, report.output_bytes,
            report.workspace_peak_in_use_bytes, report.workspace_reserved_bytes,
            report.workspace_configured_limit_bytes, report.worker_threads,
            report.estimated_worker_stack_bytes, report.observed_peak_with_worker_stacks_bytes,
            esc(&error.to_string())
        ),
    )
}

fn timed_loop(
    session: &mut Session,
    shared: &BTreeMap<String, Arc<Tensor>>,
    owned: &BTreeMap<String, Tensor>,
    use_shared: bool,
    iterations: usize,
) -> (Vec<u64>, bool) {
    let warmup = if use_shared {
        session.run_named_shared(shared)
    } else {
        session.run_named(owned)
    };
    let mut ok = warmup.is_ok();
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let result = if use_shared {
            session.run_named_shared(shared)
        } else {
            session.run_named(owned)
        };
        if result.is_err() {
            ok = false;
            break;
        }
        samples.push(start.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    (samples, ok)
}

fn median(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        0
    } else {
        samples[samples.len() / 2]
    }
}

fn bench(root: &Path) -> (bool, String) {
    let runtime = Runtime::with_defaults().unwrap();
    let mut entries = Vec::new();
    let mut all = true;
    for (key, iterations) in BENCH_CASES {
        let fixture = FIXTURES.iter().find(|f| f.key == *key).unwrap();
        let model = match runtime.load_onnx_file(root.join(fixture.model)) {
            Ok(value) => value,
            Err(_) => {
                all = false;
                continue;
            }
        };
        let inputs = load_fixture_inputs(root, fixture).unwrap();
        let shared: BTreeMap<String, Arc<Tensor>> = inputs
            .iter()
            .map(|(name, tensor)| (name.clone(), Arc::new(tensor.clone())))
            .collect();
        let mut auto_session = runtime
            .create_session(&model, ExecutionOptions::default())
            .unwrap();
        let mut scalar_session = runtime
            .create_session_with_simd(&model, ExecutionOptions::default(), SimdMode::Scalar)
            .unwrap();
        let (auto_shared, shared_ok) =
            timed_loop(&mut auto_session, &shared, &inputs, true, *iterations);
        let (auto_owned, owned_ok) =
            timed_loop(&mut auto_session, &shared, &inputs, false, *iterations);
        let (scalar_shared, scalar_ok) =
            timed_loop(&mut scalar_session, &shared, &inputs, true, *iterations);
        let ok = shared_ok && owned_ok && scalar_ok;
        all &= ok;
        let mean = if auto_shared.is_empty() {
            0
        } else {
            auto_shared.iter().sum::<u64>() / auto_shared.len() as u64
        };
        entries.push(format!(
            "\"{key}\":{{\"iterations\":{},\"ok\":{ok},\"median_ns\":{},\"mean_ns\":{mean},\"min_ns\":{},\"max_ns\":{},\"owned_median_ns\":{},\"scalar_median_ns\":{}}}",
            auto_shared.len(),
            median(&auto_shared),
            auto_shared.first().copied().unwrap_or(0),
            auto_shared.last().copied().unwrap_or(0),
            median(&auto_owned),
            median(&scalar_shared)
        ));
    }
    (all, format!("{{{}}}", entries.join(",")))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut data_dir = PathBuf::from(".");
    let mut bench_enabled = false;
    let mut json_out: Option<PathBuf> = None;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--data-dir" => {
                data_dir = PathBuf::from(&args[index + 1]);
                index += 2;
            }
            "--json-out" => {
                json_out = Some(PathBuf::from(&args[index + 1]));
                index += 2;
            }
            "--bench" => {
                bench_enabled = true;
                index += 1;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let platform = detect_platform_features();
    let backend = CpuBackend::new().unwrap();
    let runtime = Runtime::with_defaults().unwrap();
    let mut all_passed = true;
    let mut functional = Vec::new();
    for fixture in FIXTURES {
        let scalar = run_fixture_mode(&data_dir, fixture, SimdMode::Scalar, &runtime);
        let auto = run_fixture_mode(&data_dir, fixture, SimdMode::Auto, &runtime);
        all_passed &= scalar.passed && auto.passed;
        functional.push(format!(
            "\"{}\":{{\"scalar\":{},\"auto\":{}}}",
            fixture.key, scalar.json, auto.json
        ));
    }
    let (special_ok, special_json) = special_checks();
    all_passed &= special_ok;
    let (memory_ok, memory_json) = memory_checks(&data_dir);
    all_passed &= memory_ok;
    let bench_json = if bench_enabled {
        let (bench_ok, json) = bench(&data_dir);
        all_passed &= bench_ok;
        json
    } else {
        "null".to_string()
    };
    let output_present = data_dir.join("models/tiny_mlp.onnx").is_file();
    let json = format!(
        "{{\"schema\":\"edge-cross-v1\",\"runtime_version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"platform\":{{\"os\":\"{}\",\"arch\":\"{}\",\"avx2\":{},\"fma\":{},\"neon\":{},\"rvv\":{},\"simd_available\":{},\"note\":\"{}\"}},\"backend\":{{\"simd_active\":{},\"kernel_path\":\"{}\",\"features\":{{\"avx2\":{},\"fma\":{},\"avx512f\":{}}}}},\"data_dir\":\"{}\",\"data_present\":{output_present},\"all_passed\":{all_passed},\"functional\":{{{}}},\"special\":{special_json},\"memory_budget\":{memory_json},\"bench\":{bench_json}}}",
        esc(env!("CARGO_PKG_VERSION")),
        std::env::consts::OS,
        std::env::consts::ARCH,
        platform.os,
        platform.arch,
        platform.avx2,
        platform.fma,
        platform.neon,
        platform.rvv,
        platform.simd_available,
        esc(platform.note),
        backend.simd_active(),
        backend.kernel_path(),
        backend.features().avx2,
        backend.features().fma,
        backend.features().avx512f,
        esc(&data_dir.display().to_string()),
        functional.join(",")
    );
    if let Some(path) = json_out {
        if let Err(error) = fs::write(&path, &json) {
            eprintln!("cannot write {}: {error}", path.display());
            std::process::exit(3);
        }
    }
    println!("{json}");
    if !all_passed {
        std::process::exit(1);
    }
}
