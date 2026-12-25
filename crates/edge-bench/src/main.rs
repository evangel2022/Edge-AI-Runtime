// SPDX-License-Identifier: Apache-2.0
//! Reproducible micro/meso benchmarks for Edge AI Runtime.
//!
//! The binary emits JSON with every sample (not only averages) so reviewers can
//! recompute statistics. It never invokes or links another inference runtime.

use edge_runtime::{
    read_tensor_file, AttributeValue, Attributes, DType, Graph, Runtime, Shape, Tensor,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const MODEL_RELATIVE: &str = "models/tiny_mlp.onnx";
const MODEL_INPUT_RELATIVE: &str = "models/tiny_mlp_input.etnf";

#[derive(Debug, Clone)]
struct Summary {
    iterations: usize,
    mean_ns: u64,
    median_ns: u64,
    p95_ns: u64,
    min_ns: u64,
    max_ns: u64,
}

impl Summary {
    fn from_samples(samples: &[u64]) -> Self {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let len = sorted.len();
        let sum: u128 = samples.iter().map(|&value| u128::from(value)).sum();
        let mean_ns = if len == 0 {
            0
        } else {
            (sum / len as u128) as u64
        };
        let median_ns = if len == 0 {
            0
        } else if len % 2 == 1 {
            sorted[len / 2]
        } else {
            ((u128::from(sorted[len / 2 - 1]) + u128::from(sorted[len / 2])) / 2) as u64
        };
        let p95_index = if len == 0 { 0 } else { ((len - 1) * 95) / 100 };
        Self {
            iterations: len,
            mean_ns,
            median_ns,
            p95_ns: sorted.get(p95_index).copied().unwrap_or(0),
            min_ns: sorted.first().copied().unwrap_or(0),
            max_ns: sorted.last().copied().unwrap_or(0),
        }
    }

    fn json(&self) -> String {
        format!(
            "{{\"iterations\":{},\"mean_ns\":{},\"median_ns\":{},\"p95_ns\":{},\"min_ns\":{},\"max_ns\":{}}}",
            self.iterations, self.mean_ns, self.median_ns, self.p95_ns, self.min_ns, self.max_ns
        )
    }
}

fn samples_json(samples: &[u64]) -> String {
    let mut output = String::from("[");
    for (index, sample) in samples.iter().enumerate() {
        if index != 0 {
            output.push(',');
        }
        let _ = write!(output, "{sample}");
    }
    output.push(']');
    output
}

fn measure<F>(warmup: usize, runs: usize, mut operation: F) -> Vec<u64>
where
    F: FnMut(),
{
    for _ in 0..warmup {
        operation();
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        operation();
        samples.push(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
    }
    samples
}

fn shape(dims: &[usize]) -> Shape {
    Shape::new(dims).unwrap()
}

fn repo_path(relative: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
        .display()
        .to_string()
}

fn json_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control <= '\u{001f}' => {
                let _ = write!(output, "\\u{:04x}", control as u32);
            }
            other => output.push(other),
        }
    }
    output.push('"');
    output
}

fn tensor_benchmarks() -> String {
    let small = shape(&[64, 64]);
    let medium = shape(&[256, 256]);
    let large = shape(&[1024, 1024]);
    let values_small = vec![0.25f32; 64 * 64];
    let base = Tensor::from_f32(medium.clone(), &vec![1.0f32; 256 * 256]).unwrap();
    let transposed = base.clone().transpose(&[1, 0]).unwrap();

    let cases: Vec<(&str, usize, usize, Vec<u64>)> = vec![
        (
            "zeros_f32_64x64_16KiB",
            100,
            5_000,
            measure(100, 5_000, || {
                let tensor = Tensor::zeros(small.clone(), DType::F32).unwrap();
                black_box(tensor);
            }),
        ),
        (
            "zeros_f32_256x256_256KiB",
            50,
            1_000,
            measure(50, 1_000, || {
                let tensor = Tensor::zeros(medium.clone(), DType::F32).unwrap();
                black_box(tensor);
            }),
        ),
        (
            "zeros_f32_1024x1024_4MiB",
            10,
            150,
            measure(10, 150, || {
                let tensor = Tensor::zeros(large.clone(), DType::F32).unwrap();
                black_box(tensor);
            }),
        ),
        (
            "from_f32_64x64_deep_copy",
            100,
            5_000,
            measure(100, 5_000, || {
                let tensor = Tensor::from_f32(small.clone(), &values_small).unwrap();
                black_box(tensor);
            }),
        ),
        (
            "clone_f32_256x256_deep_copy",
            50,
            400,
            measure(50, 400, || {
                let tensor = base.clone();
                black_box(tensor);
            }),
        ),
        (
            "to_contiguous_transposed_256x256",
            20,
            100,
            measure(20, 100, || {
                let tensor = transposed.to_contiguous().unwrap();
                black_box(tensor);
            }),
        ),
    ];
    let mut entries = Vec::new();
    for (name, warmup, runs, samples) in cases {
        entries.push(format!(
            "{{\"name\":{},\"warmup\":{},\"runs\":{},\"summary\":{},\"samples_ns\":{}}}",
            json_escape(name),
            warmup,
            runs,
            Summary::from_samples(&samples).json(),
            samples_json(&samples)
        ));
    }
    format!("[{}]", entries.join(","))
}

struct OpBenchmark {
    name: &'static str,
    op_type: &'static str,
    input_specs: Vec<(&'static str, DType, Shape)>,
    output_shape: Shape,
    output_dtype: DType,
    attributes: Attributes,
    warmup: usize,
    runs: usize,
}

fn softmax_attributes() -> Attributes {
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(-1));
    attributes
}

fn single_operator_benchmarks(runtime: &Runtime) -> String {
    let cases = vec![
        OpBenchmark {
            name: "add_f32_256x256",
            op_type: "Add",
            input_specs: vec![
                ("left", DType::F32, shape(&[256, 256])),
                ("right", DType::F32, shape(&[256, 256])),
            ],
            output_shape: shape(&[256, 256]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 20,
            runs: 150,
        },
        OpBenchmark {
            name: "mul_f32_256x256",
            op_type: "Mul",
            input_specs: vec![
                ("left", DType::F32, shape(&[256, 256])),
                ("right", DType::F32, shape(&[256, 256])),
            ],
            output_shape: shape(&[256, 256]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 20,
            runs: 150,
        },
        OpBenchmark {
            name: "relu_f32_256x256",
            op_type: "ReLU",
            input_specs: vec![("input", DType::F32, shape(&[256, 256]))],
            output_shape: shape(&[256, 256]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 20,
            runs: 150,
        },
        OpBenchmark {
            name: "sigmoid_f32_256x256",
            op_type: "Sigmoid",
            input_specs: vec![("input", DType::F32, shape(&[256, 256]))],
            output_shape: shape(&[256, 256]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 10,
            runs: 80,
        },
        OpBenchmark {
            name: "softmax_f32_32x256_axis_minus1",
            op_type: "Softmax",
            input_specs: vec![("input", DType::F32, shape(&[32, 256]))],
            output_shape: shape(&[32, 256]),
            output_dtype: DType::F32,
            attributes: softmax_attributes(),
            warmup: 20,
            runs: 150,
        },
        OpBenchmark {
            name: "matmul_f32_128x128x128",
            op_type: "MatMul",
            input_specs: vec![
                ("left", DType::F32, shape(&[128, 128])),
                ("right", DType::F32, shape(&[128, 128])),
            ],
            output_shape: shape(&[128, 128]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 5,
            runs: 30,
        },
        OpBenchmark {
            name: "identity_f32_256x256",
            op_type: "Identity",
            input_specs: vec![("input", DType::F32, shape(&[256, 256]))],
            output_shape: shape(&[256, 256]),
            output_dtype: DType::F32,
            attributes: Attributes::new(),
            warmup: 20,
            runs: 150,
        },
    ];

    let mut entries = Vec::new();
    for case in cases {
        let mut graph = Graph::new(case.name);
        let mut input_ids = Vec::new();
        let mut named_inputs = BTreeMap::new();
        for (name, dtype, tensor_shape) in &case.input_specs {
            let value_id = graph.add_input(name, *dtype, tensor_shape.clone()).unwrap();
            input_ids.push(value_id);
            let tensor = Tensor::from_f32(
                tensor_shape.clone(),
                &vec![0.5f32; tensor_shape.num_elements()],
            )
            .unwrap();
            named_inputs.insert((*name).to_string(), tensor);
        }
        let output = graph
            .add_node_single(
                case.op_type,
                "node",
                &input_ids,
                "output",
                case.attributes.clone(),
            )
            .unwrap();
        graph.mark_output(output).unwrap();
        let model = runtime.model_from_graph(graph).unwrap();
        let mut session = runtime.create_session_default(&model).unwrap();
        for _ in 0..case.warmup {
            let result = session.run_named(&named_inputs).unwrap();
            black_box(result);
        }
        let mut wall_samples = Vec::with_capacity(case.runs);
        let mut kernel_samples = Vec::with_capacity(case.runs);
        let mut last_stats = None;
        for _ in 0..case.runs {
            let start = Instant::now();
            let result = session.run_named(&named_inputs).unwrap();
            wall_samples.push(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
            kernel_samples.push(result.stats().total_op_elapsed_ns);
            last_stats = Some(result.stats().clone());
            black_box(result);
        }
        let stats = last_stats.expect("at least one measured run");
        let input_descriptions: Vec<String> = case
            .input_specs
            .iter()
            .map(|(name, dtype, tensor_shape)| {
                format!(
                    "{{\"name\":{},\"dtype\":{},\"shape\":{}}}",
                    json_escape(name),
                    json_escape(dtype.name()),
                    json_escape(&tensor_shape.to_string())
                )
            })
            .collect();
        let peak_workspace = session.pool_stats().peak_in_use_bytes;
        entries.push(format!(
            "{{\"name\":{},\"op_type\":{},\"inputs\":[{}],\"output_shape\":{},\"output_dtype\":{},\"warmup\":{},\"runs\":{},\"wall_ns\":{},\"kernel_ns\":{},\"wall_samples_ns\":{},\"kernel_samples_ns\":{},\"workspace_peak_bytes\":{},\"last_run_workspace\":{{\"allocations\":{},\"reservations\":{},\"reuses\":{},\"in_use_bytes_at_end\":{}}},\"notes\":\"wall includes input binding copies, allocation, kernel, output deep copies and cleanup; kernel_ns is the profiled kernel-only sum\"}}",
            json_escape(case.name),
            json_escape(case.op_type),
            input_descriptions.join(","),
            json_escape(&case.output_shape.to_string()),
            json_escape(case.output_dtype.name()),
            case.warmup,
            case.runs,
            Summary::from_samples(&wall_samples).json(),
            Summary::from_samples(&kernel_samples).json(),
            samples_json(&wall_samples),
            samples_json(&kernel_samples),
            peak_workspace,
            stats.workspace.allocations,
            stats.workspace.reservations,
            stats.workspace.reuses,
            stats.workspace.in_use_bytes_at_end
        ));
    }
    format!("[{}]", entries.join(","))
}

fn model_benchmarks(runtime: &Runtime) -> (String, String) {
    let model_path = repo_path(MODEL_RELATIVE);
    let input_path = repo_path(MODEL_INPUT_RELATIVE);
    let load_samples = measure(5, 50, || {
        let model = runtime.load_onnx_file(&model_path).unwrap();
        black_box(model);
    });
    let loaded = runtime.load_onnx_file(&model_path).unwrap();
    let compile_samples = measure(5, 100, || {
        let session = runtime.create_session_default(&loaded).unwrap();
        black_box(session);
    });
    let input = read_tensor_file(&input_path).unwrap();
    let mut named = BTreeMap::new();
    named.insert("x".to_string(), input);
    let mut session = runtime.create_session_default(&loaded).unwrap();
    for _ in 0..100 {
        let result = session.run_named(&named).unwrap();
        black_box(result);
    }
    let mut wall_samples = Vec::with_capacity(2_000);
    let mut kernel_samples = Vec::with_capacity(2_000);
    let mut last_stats = None;
    for _ in 0..2_000 {
        let start = Instant::now();
        let result = session.run_named(&named).unwrap();
        wall_samples.push(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        kernel_samples.push(result.stats().total_op_elapsed_ns);
        last_stats = Some(result.stats().clone());
        black_box(result);
    }
    let last_stats = last_stats.expect("at least one measured run");
    let peak = session.pool_stats().peak_in_use_bytes;
    let reserved = session.pool_stats().reserved_bytes;
    let model_json = format!(
        "{{\"path\":{},\"format\":\"onnx\",\"ir_version\":{},\"opset\":{},\"nodes\":{},\"constant_bytes\":{},\"model_load\":{{\"warmup\":5,\"runs\":50,\"summary\":{},\"samples_ns\":{}}},\"session_compile\":{{\"warmup\":5,\"runs\":100,\"summary\":{},\"samples_ns\":{}}},\"inference\":{{\"warmup\":100,\"runs\":2000,\"wall_ns\":{},\"kernel_ns\":{},\"wall_samples_ns\":{},\"kernel_samples_ns\":{}}},\"workspace\":{{\"peak_in_use_bytes\":{},\"reserved_bytes\":{},\"last_run_allocations\":{},\"last_run_reservations\":{},\"last_run_reuses\":{},\"in_use_bytes_at_end\":{}}}}}",
        json_escape(MODEL_RELATIVE),
        loaded.info().onnx.as_ref().map(|value| value.ir_version).unwrap_or(0),
        loaded.info().onnx.as_ref().map(|value| value.opset_version).unwrap_or(0),
        loaded.info().node_count,
        loaded.info().constant_bytes,
        Summary::from_samples(&load_samples).json(),
        samples_json(&load_samples),
        Summary::from_samples(&compile_samples).json(),
        samples_json(&compile_samples),
        Summary::from_samples(&wall_samples).json(),
        Summary::from_samples(&kernel_samples).json(),
        samples_json(&wall_samples),
        samples_json(&kernel_samples),
        peak,
        reserved,
        last_stats.workspace.allocations,
        last_stats.workspace.reservations,
        last_stats.workspace.reuses,
        last_stats.workspace.in_use_bytes_at_end
    );
    (model_json, peak.to_string())
}

fn run_benchmarks() -> String {
    let runtime = Runtime::with_defaults().unwrap();
    let tensor = tensor_benchmarks();
    let operators = single_operator_benchmarks(&runtime);
    let (model_json, _peak) = model_benchmarks(&runtime);
    let cpus = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(0);
    format!(
 "{{\"schema\":\"edge-bench-v1\",\"runtime_version\":{},\"build_profile\":{},\"backend\":{},\"device\":{},\"threads\":1,\"os\":{},\"arch\":{},\"pointer_width\":{},\"logical_cpus\":{},\"multi_thread\":\"P2 edge-bench harness is single-threaded (threads=1); SIMD/thread/ORT comparisons are in the separate P1/P2 benchmark harness\",\"warmup_note\":\"warmup counts are recorded per case; every measured sample is included in *_samples_ns\",\"tensor\":{},\"single_operator\":{},\"graph\":{{\"name\":\"tiny_mlp_6node_onnx\",\"see\":\"model.inference\"}},\"model\":{}}}",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(if cfg!(debug_assertions) { "debug" } else { "release" }),
        json_escape(runtime.backend_name()),
        json_escape(runtime.device()),
        json_escape(env::consts::OS),
        json_escape(env::consts::ARCH),
        usize::BITS,
        cpus,
        tensor,
        operators,
        model_json
    )
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut output_path: Option<String> = None;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--output" => {
                index += 1;
                let Some(value) = args.get(index) else {
                    eprintln!("--output requires a file path");
                    std::process::exit(2);
                };
                output_path = Some(value.clone());
            }
            "--help" | "-h" => {
                println!("Usage: edge-bench [--output <JSON_PATH>]");
                println!(
                    "Runs tensor, single-operator, graph/model-load and inference benchmarks."
                );
                return;
            }
            other => {
                eprintln!("unknown argument '{other}'");
                std::process::exit(2);
            }
        }
        index += 1;
    }
    let json = run_benchmarks();
    if let Some(path) = output_path {
        if let Some(parent) = Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(error) = fs::create_dir_all(parent) {
                    eprintln!(
                        "cannot create output directory '{}': {error}",
                        parent.display()
                    );
                    std::process::exit(1);
                }
            }
        }
        if let Err(error) = fs::write(&path, format!("{json}\n")) {
            eprintln!("cannot write '{path}': {error}");
            std::process::exit(1);
        }
    }
    println!("{json}");
}
