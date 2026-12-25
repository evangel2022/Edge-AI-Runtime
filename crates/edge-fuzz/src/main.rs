// SPDX-License-Identifier: Apache-2.0
//! Deterministic bounded fuzzing for Tensor, Graph, and ONNX Parser paths.
//!
//! This is a seed-reproducible property/mutation harness with zero third-party
//! dependencies, not a coverage-guided fuzzer and not a substitute for a full
//! security audit. All random choices come from the supplied seed.

use edge_core::{DType, Layout, Shape, Tensor};
use edge_onnx::{import_onnx_bytes, OnnxLimits};
use edge_ops::{AttributeValue, Attributes};
use edge_runtime::{Graph, Runtime};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next() % upper as u64) as usize
        }
    }
    fn choose<'a, T>(&mut self, values: &'a [T]) -> &'a T {
        &values[self.range(values.len())]
    }
    fn chance(&mut self, one_in: usize) -> bool {
        self.range(one_in) == 0
    }
}

#[derive(Default)]
struct TargetStats {
    cases: u64,
    panics: u64,
    expected_errors: u64,
    successes: u64,
    first_failure: Option<String>,
}

impl TargetStats {
    fn observe<T>(&mut self, iteration: usize, result: std::thread::Result<T>) -> Option<T> {
        self.cases += 1;
        match result {
            Ok(value) => Some(value),
            Err(payload) => {
                self.panics += 1;
                if self.first_failure.is_none() {
                    self.first_failure = Some(format!(
                        "iteration {iteration}: panic: {}",
                        panic_message(payload)
                    ));
                }
                None
            }
        }
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".into()
    }
}

fn random_shape(rng: &mut Rng) -> Shape {
    let rank = rng.range(5);
    let mut dims = Vec::with_capacity(rank);
    let mut elements = 1usize;
    for _ in 0..rank {
        let dim = rng.range(7);
        if elements.saturating_mul(dim.max(1)) > 4096 {
            dims.push(1);
        } else {
            dims.push(dim);
            if dim > 0 {
                elements = elements.saturating_mul(dim);
            }
        }
    }
    Shape::new(dims).unwrap_or_else(|_| Shape::scalar())
}

fn fuzz_tensor(seed: u64, iterations: usize, stats: &mut TargetStats) {
    let mut rng = Rng(seed ^ 0x54454E534F52);
    let dtypes = [DType::F32, DType::I32, DType::I64, DType::U8];
    for iteration in 0..iterations {
        let dtype = *rng.choose(&dtypes);
        let shape = random_shape(&mut rng);
        let output = stats.observe(
            iteration,
            catch_unwind(AssertUnwindSafe(|| {
                let mut tensor = Tensor::zeros(shape.clone(), dtype).unwrap();
                let elements = tensor.num_elements();
                match dtype {
                    DType::F32 => {
                        for (index, slot) in tensor.as_f32_mut().unwrap().iter_mut().enumerate() {
                            *slot = (index as f32) * 0.25 - 3.0;
                        }
                    }
                    DType::I32 => {
                        for (index, slot) in tensor.as_i32_mut().unwrap().iter_mut().enumerate() {
                            *slot = index as i32 - 4;
                        }
                    }
                    DType::I64 => {
                        for (index, slot) in tensor.as_i64_mut().unwrap().iter_mut().enumerate() {
                            *slot = index as i64 - 9;
                        }
                    }
                    DType::U8 => {
                        for (index, slot) in tensor.as_u8_mut().unwrap().iter_mut().enumerate() {
                            *slot = (index % 251) as u8;
                        }
                    }
                }
                let contiguous = tensor.to_contiguous().unwrap();
                assert_eq!(contiguous.num_elements(), elements);
                assert_eq!(contiguous.dtype(), dtype);
                assert_eq!(contiguous.shape(), &shape);
                let clone = tensor.clone();
                assert_eq!(clone.as_bytes_for_test(), contiguous.as_bytes_for_test());
                assert!(tensor.as_f32().is_err() == (dtype != DType::F32));
                if shape.rank() > 0 {
                    let permutation: Vec<usize> = (0..shape.rank()).rev().collect();
                    let view = tensor
                        .reshape(shape.clone())
                        .unwrap()
                        .transpose(&permutation)
                        .unwrap();
                    assert_eq!(view.num_elements(), elements);
                    let dense = view.to_contiguous().unwrap();
                    assert_eq!(dense.num_elements(), elements);
                }
                // Random layout metadata must never panic, even for invalid strides.
                let rank = rng.range(4);
                let dims: Vec<usize> = (0..rank).map(|_| rng.range(5)).collect();
                let strides: Vec<usize> = (0..rank).map(|_| rng.range(64)).collect();
                let offset = rng.range(16);
                let _ = Layout::from_strides(&Shape::new(dims).unwrap(), strides, offset);
                // Invalid allocation/shape combinations should return errors, not panic.
                let _ = Tensor::zeros(
                    Shape::new([usize::MAX, 2]).unwrap_or(Shape::scalar()),
                    dtype,
                );
            })),
        );
        if output.is_some() {
            stats.successes += 1;
        }
    }
}

trait TensorBytes {
    fn as_bytes_for_test(&self) -> Vec<u8>;
}

impl TensorBytes for Tensor {
    fn as_bytes_for_test(&self) -> Vec<u8> {
        match self.dtype() {
            DType::F32 => self
                .as_f32()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            DType::I32 => self
                .as_i32()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            DType::I64 => self
                .as_i64()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            DType::U8 => self.as_u8().unwrap().to_vec(),
        }
    }
}

fn fuzz_graph(seed: u64, iterations: usize, stats: &mut TargetStats) {
    let mut rng = Rng(seed ^ 0x4752415048);
    for iteration in 0..iterations {
        let runtime = Runtime::with_defaults().unwrap();
        let mut graph = Graph::new(format!("fuzz_graph_{iteration}"));
        let rank = 1 + rng.range(3);
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(1 + rng.range(4));
        }
        let mut current_shape = Shape::new(dims.clone()).unwrap();
        let input = graph
            .add_input("x", DType::F32, current_shape.clone())
            .unwrap();
        let mut current = input;
        let steps = 2 + rng.range(5);
        for step in 0..steps {
            let op = rng.range(9);
            let name = format!("n{step}");
            let output = format!("v{step}");
            let mut attributes = Attributes::new();
            let op_name = match op {
                0 => "ReLU",
                1 => "Sigmoid",
                2 => {
                    let axis = if rng.chance(15) {
                        20
                    } else {
                        rng.range(current_shape.rank()) as i64 - current_shape.rank() as i64
                    };
                    attributes.insert("axis".into(), AttributeValue::Int(axis));
                    "Softmax"
                }
                3 => "Identity",
                4 => {
                    let permutation: Vec<i64> = (0..current_shape.rank() as i64).rev().collect();
                    attributes.insert("perm".into(), AttributeValue::Ints(permutation));
                    current_shape = Shape::new(
                        current_shape
                            .dims()
                            .iter()
                            .rev()
                            .copied()
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                    "Transpose"
                }
                5 => {
                    let axis = rng.range(current_shape.rank() + 1) as i64;
                    attributes.insert("axis".into(), AttributeValue::Int(axis));
                    current_shape = Shape::new([
                        current_shape.dims()[..axis as usize]
                            .iter()
                            .product::<usize>(),
                        current_shape.dims()[axis as usize..]
                            .iter()
                            .product::<usize>(),
                    ])
                    .unwrap();
                    "Flatten"
                }
                6 => {
                    attributes.insert("axes".into(), AttributeValue::Ints(vec![0]));
                    attributes.insert("keepdims".into(), AttributeValue::Int(1));
                    current_shape = Shape::new(
                        std::iter::once(1)
                            .chain(current_shape.dims().iter().skip(1).copied())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                    "ReduceMean"
                }
                7 if current_shape.rank() >= 3 => {
                    let mut dims = current_shape.dims().to_vec();
                    for dim in &mut dims[2..] {
                        *dim = 1;
                    }
                    current_shape = Shape::new(dims).unwrap();
                    "GlobalAveragePool"
                }
                _ => "Identity",
            };
            let value = graph
                .add_node_single(op_name, &name, &[current], &output, attributes)
                .unwrap();
            current = value;
        }
        graph.mark_output(current).unwrap();
        let outcome = stats.observe(
            iteration,
            catch_unwind(AssertUnwindSafe(|| {
                black_box(runtime.model_from_graph(graph).and_then(|model| {
                    let mut session = runtime.create_session_default(&model)?;
                    let mut inputs = BTreeMap::new();
                    inputs.insert(
                        "x".to_string(),
                        Tensor::zeros(Shape::new(dims).unwrap(), DType::F32).unwrap(),
                    );
                    session
                        .run_named(&inputs)
                        .map(|result| black_box(result.stats().nodes_executed))
                }))
            })),
        );
        match outcome {
            Some(Ok(_)) => stats.successes += 1,
            Some(Err(_)) => stats.expected_errors += 1,
            None => {}
        }
    }
}

fn fuzz_onnx(seed: u64, iterations: usize, stats: &mut TargetStats, root: &Path) {
    let mut corpus: Vec<Vec<u8>> = Vec::new();
    for relative in [
        "models/tiny_mlp.onnx",
        "models/ops_showcase.onnx",
        "models/constant_branch.onnx",
        "models/p1/p1_concat.onnx",
        "models/p1/p1_reshape_transpose.onnx",
        "models/p1/p1_gemm_pool.onnx",
    ] {
        if let Ok(bytes) = fs::read(root.join(relative)) {
            corpus.push(bytes);
        }
    }
    if corpus.is_empty() {
        stats.first_failure = Some("ONNX corpus is empty; generate P0/P1 fixtures first".into());
        return;
    }
    let mut rng = Rng(seed ^ 0x4F4E4E58);
    let limits = OnnxLimits::default();
    for iteration in 0..iterations {
        let base = rng.choose(&corpus).clone();
        let mut bytes = base;
        let mutations = 1 + rng.range(8);
        for _ in 0..mutations {
            if bytes.is_empty() {
                break;
            }
            match rng.range(5) {
                0 => {
                    let index = rng.range(bytes.len());
                    bytes[index] ^= 1u8 << rng.range(8);
                }
                1 => {
                    let index = rng.range(bytes.len());
                    bytes[index] = bytes[index].wrapping_add((rng.range(255) + 1) as u8);
                }
                2 => {
                    let index = rng.range(bytes.len());
                    bytes.truncate(index);
                }
                3 => {
                    let index = rng.range(bytes.len() + 1);
                    bytes.insert(index, rng.next() as u8);
                }
                _ => {
                    let index = rng.range(bytes.len());
                    bytes.remove(index);
                }
            }
        }
        let outcome = stats.observe(
            iteration,
            catch_unwind(AssertUnwindSafe(|| {
                import_onnx_bytes(black_box(&bytes), &limits)
            })),
        );
        match outcome {
            Some(Ok(_)) => stats.successes += 1,
            Some(Err(_)) => stats.expected_errors += 1,
            None => {}
        }
    }
}

fn stats_json(stats: &TargetStats) -> String {
    format!(
        "{{\"cases\":{},\"successes\":{},\"expected_errors\":{},\"panics\":{},\"first_failure\":{}}}",
        stats.cases,
        stats.successes,
        stats.expected_errors,
        stats.panics,
        stats
            .first_failure
            .as_ref()
            .map(|message| format!("\"{}\"", message.replace('\\', "\\\\").replace('"', "\\\"")))
            .unwrap_or_else(|| "null".into())
    )
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut seed = 0xE1D6_0002u64;
    let mut iterations = 500usize;
    let mut target = "all".to_string();
    let mut output: Option<String> = None;
    let mut index = 0usize;
    while index < args.len() {
        let key = args[index].as_str();
        let Some(value) = args.get(index + 1) else {
            eprintln!("missing value for {key}");
            std::process::exit(2);
        };
        match key {
            "--seed" => {
                let text = value.trim_start_matches("0x").trim_start_matches("0X");
                seed = u64::from_str_radix(text, 16).unwrap_or_else(|_| {
                    eprintln!("invalid --seed '{value}'");
                    std::process::exit(2);
                });
            }
            "--iterations" => {
                iterations = value.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --iterations '{value}'");
                    std::process::exit(2);
                });
            }
            "--target" => target = value.clone(),
            "--output" => output = Some(value.clone()),
            other => {
                eprintln!("unknown argument '{other}'");
                std::process::exit(2);
            }
        }
        index += 2;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::panic::set_hook(Box::new(|_| {}));
    let mut tensor_stats = TargetStats::default();
    let mut graph_stats = TargetStats::default();
    let mut onnx_stats = TargetStats::default();
    if target == "all" || target == "tensor" {
        fuzz_tensor(seed, iterations, &mut tensor_stats);
    }
    if target == "all" || target == "graph" {
        fuzz_graph(seed, iterations, &mut graph_stats);
    }
    if target == "all" || target == "onnx" {
        fuzz_onnx(seed, iterations, &mut onnx_stats, &root);
    }
    let panics = tensor_stats.panics + graph_stats.panics + onnx_stats.panics;
    let json = format!(
        "{{\"schema\":\"edge-fuzz-v1\",\"seed\":{},\"iterations_per_target\":{},\"target\":\"{}\",\"mode\":\"deterministic bounded property/mutation fuzzing; not coverage-guided\",\"tensor\":{},\"graph\":{},\"onnx\":{},\"total_panics\":{},\"status\":\"{}\"}}",
        seed,
        iterations,
        target.replace('"', ""),
        stats_json(&tensor_stats),
        stats_json(&graph_stats),
        stats_json(&onnx_stats),
        panics,
        if panics == 0 { "passed" } else { "failed" }
    );
    if let Some(path) = output {
        if let Some(parent) = Path::new(&path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(error) = fs::write(&path, format!("{json}\n")) {
            eprintln!("cannot write '{path}': {error}");
            std::process::exit(1);
        }
    }
    println!("{json}");
    if panics > 0 {
        std::process::exit(1);
    }
}
