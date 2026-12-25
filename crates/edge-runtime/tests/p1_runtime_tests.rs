// SPDX-License-Identifier: Apache-2.0
use edge_runtime::{
    read_tensor_file, DType, Error, ExecutionOptions, Runtime, Shape, SimdMode, Tensor,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn named(pairs: &[(&str, &str)]) -> BTreeMap<String, Tensor> {
    pairs
        .iter()
        .map(|(name, file)| {
            (
                (*name).to_string(),
                read_tensor_file(repo_path(file)).expect("fixture input must load"),
            )
        })
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (*a - *e).abs() <= tolerance,
            "index {index}: actual {a}, expected {e}"
        );
    }
}

fn check_fixture(
    model_file: &str,
    inputs: &[(&str, &str)],
    outputs: &[(&str, &str)],
    simd_mode: SimdMode,
    threads: usize,
) {
    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime.load_onnx_file(repo_path(model_file)).unwrap();
    let options = ExecutionOptions {
        threads,
        ..ExecutionOptions::default()
    };
    let mut session = runtime
        .create_session_with_simd(&model, options, simd_mode)
        .unwrap();
    let result = session.run_named(&named(inputs)).unwrap();
    for (name, file) in outputs {
        let expected = read_tensor_file(repo_path(file)).unwrap();
        let actual = result.output(name).unwrap();
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(actual.shape(), expected.shape());
        assert_close(actual.as_f32().unwrap(), expected.as_f32().unwrap(), 1e-5);
    }
    assert_eq!(result.stats().workspace.in_use_bytes_at_end, 0);
}

type FixtureSpec<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a [(&'a str, &'a str)]);

#[test]
fn p1_onnx_operator_fixtures_match_ort_with_scalar_simd_and_threads() {
    let fixtures: [FixtureSpec<'_>; 6] = [
        (
            "models/p1/p1_reshape_transpose.onnx",
            &[("x", "models/p1/p1_reshape_x.etnf")],
            &[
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
        ),
        (
            "models/p1/p1_concat.onnx",
            &[
                ("a", "models/p1/p1_concat_a.etnf"),
                ("b", "models/p1/p1_concat_b.etnf"),
                ("c", "models/p1/p1_concat_c.etnf"),
            ],
            &[("joined", "models/p1/concat_joined_expected.etnf")],
        ),
        (
            "models/p1/p1_gemm_pool.onnx",
            &[("images", "models/p1/p1_images.etnf")],
            &[
                ("pooled", "models/p1/gemm_pool_pooled_expected.etnf"),
                ("probs", "models/p1/gemm_pool_probs_expected.etnf"),
            ],
        ),
        (
            "models/p1/p1_gemm_transposed.onnx",
            &[("x", "models/p1/p1_gemm_x.etnf")],
            &[("y", "models/p1/gemm_transposed_y_expected.etnf")],
        ),
        (
            "models/p1/p1_reduce_mean_attr.onnx",
            &[("x", "models/p1/p1_reduce_x.etnf")],
            &[("y", "models/p1/reduce_mean_attr_y_expected.etnf")],
        ),
        (
            "models/p1/p1_reduce_mean_input.onnx",
            &[("x", "models/p1/p1_reduce_x.etnf")],
            &[("y", "models/p1/reduce_mean_input_y_expected.etnf")],
        ),
    ];
    for (model, inputs, outputs) in fixtures {
        for mode in [SimdMode::Auto, SimdMode::Scalar] {
            for threads in [1usize, 2, 4] {
                check_fixture(model, inputs, outputs, mode, threads);
            }
        }
    }
}

#[test]
fn parallel_matmul_produces_overlapping_worker_trace_and_deterministic_values() {
    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/p1/p1_bench_matmul_large.onnx"))
        .unwrap();
    let inputs = named(&[("A", "models/p1/p1_bench_matmul_large_a.etnf")]);
    let expected =
        read_tensor_file(repo_path("models/p1/bench_matmul_large_Y_expected.etnf")).unwrap();
    let mut outputs_by_threads: Vec<(usize, Vec<f32>)> = Vec::new();
    for threads in [1usize, 2, 4] {
        let options = ExecutionOptions {
            threads,
            ..ExecutionOptions::default()
        };
        let mut session = runtime.create_session(&model, options).unwrap();
        let result = session.run_named(&inputs).unwrap();
        let values = result.output("Y").unwrap().as_f32().unwrap().to_vec();
        assert_close(&values, expected.as_f32().unwrap(), 1e-5);
        let stats = result.stats();
        assert_eq!(stats.nodes_executed, 1);
        assert_eq!(stats.worker_threads, threads);
        assert_eq!(stats.threads, threads);
        if threads == 1 {
            assert_eq!(stats.parallel_jobs, 0);
            assert!(stats.parallel_traces.is_empty());
        } else {
            assert!(stats.parallel_jobs >= 1);
            let job = &stats.parallel_traces[0];
            assert_eq!(job.worker_threads, threads);
            assert!(!job.calls.is_empty());
            let trace = &job.calls[0];
            assert_eq!(trace.tasks, threads);
            assert!(
                trace.workers_used >= 2,
                "parallel job did not use multiple workers: {trace:?}"
            );
            if threads == 4 {
                assert_eq!(
                    trace.workers_used, 4,
                    "four-worker job should use all workers: {trace:?}"
                );
            }
            assert!(trace.spans.len() >= 2);
            assert!(trace.spans.iter().enumerate().any(|(i, left)| {
                trace.spans.iter().skip(i + 1).any(|right| {
                    left.worker_id != right.worker_id
                        && left.start_ns < right.end_ns
                        && right.start_ns < left.end_ns
                })
            }));
            assert_eq!(stats.workspace.in_use_bytes_at_end, 0);
        }
        outputs_by_threads.push((threads, values));
        // Repeated runs on the same pool keep deterministic results and clean workspace.
        for _ in 0..5 {
            let repeated = session.run_named(&inputs).unwrap();
            assert_eq!(
                repeated.output("Y").unwrap().as_f32().unwrap(),
                outputs_by_threads.last().unwrap().1.as_slice()
            );
            assert_eq!(repeated.stats().workspace.in_use_bytes_at_end, 0);
        }
    }
    // Thread count changes row partitioning, not per-row arithmetic order.
    for window in outputs_by_threads.windows(2) {
        assert_eq!(
            window[0].1, window[1].1,
            "thread modes must be bitwise deterministic"
        );
    }
}

#[test]
fn small_models_bypass_scheduling_and_sessions_survive_parallel_cleanup() {
    let runtime = Runtime::with_defaults().unwrap();
    let tiny = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap();
    let tiny_inputs = named(&[("x", "models/tiny_mlp_input.etnf")]);
    let tiny_expected = read_tensor_file(repo_path("models/tiny_mlp_expected.etnf")).unwrap();
    let options = ExecutionOptions {
        threads: 4,
        ..ExecutionOptions::default()
    };
    let mut tiny_session = runtime.create_session(&tiny, options).unwrap();
    let result = tiny_session.run_named(&tiny_inputs).unwrap();
    assert_eq!(result.stats().parallel_jobs, 0);
    assert!(result.stats().parallel_traces.is_empty());
    assert_close(
        result.output("y").unwrap().as_f32().unwrap(),
        tiny_expected.as_f32().unwrap(),
        1e-5,
    );

    // Repeated create/run/drop cycles ensure worker threads are joined and do
    // not accumulate per inference.
    let matmul = runtime
        .load_onnx_file(repo_path("models/p1/p1_bench_matmul_large.onnx"))
        .unwrap();
    let inputs = named(&[("A", "models/p1/p1_bench_matmul_large_a.etnf")]);
    for _ in 0..8 {
        let options = ExecutionOptions {
            threads: 4,
            ..ExecutionOptions::default()
        };
        let mut session = runtime.create_session(&matmul, options).unwrap();
        let result = session.run_named(&inputs).unwrap();
        assert!(result.stats().parallel_jobs >= 1);
        assert_eq!(session.pool_stats().in_use_bytes, 0);
    }
    // A workspace failure with a thread pool still returns all checked-out blocks.
    let options = ExecutionOptions {
        threads: 4,
        workspace_limit_bytes: Some(1),
        ..ExecutionOptions::default()
    };
    let mut failing = runtime.create_session(&tiny, options).unwrap();
    let error = failing.run_named(&tiny_inputs).unwrap_err();
    assert!(matches!(error, Error::Execution { .. }));
    assert_eq!(failing.pool_stats().in_use_bytes, 0);

    // Medium MatMul (2.1M scalar multiply-adds) is below the tuned threshold
    // and must not pay worker scheduling overhead.
    let medium = runtime
        .load_onnx_file(repo_path("models/p1/p1_bench_matmul.onnx"))
        .unwrap();
    let mut medium_session = runtime
        .create_session(
            &medium,
            ExecutionOptions {
                threads: 4,
                ..ExecutionOptions::default()
            },
        )
        .unwrap();
    let medium_result = medium_session
        .run_named(&named(&[("A", "models/p1/p1_bench_matmul_a.etnf")]))
        .unwrap();
    assert_eq!(medium_result.stats().parallel_jobs, 0);
    assert!(medium_result.stats().parallel_traces.is_empty());
}

#[test]
fn independent_parallel_sessions_run_concurrently_without_cross_talk() {
    let runtime = Runtime::with_defaults().unwrap();
    let model = Arc::new(
        runtime
            .load_onnx_file(repo_path("models/p1/p1_bench_matmul_large.onnx"))
            .unwrap(),
    );
    let inputs = Arc::new(named(&[("A", "models/p1/p1_bench_matmul_large_a.etnf")]));
    let expected =
        read_tensor_file(repo_path("models/p1/bench_matmul_large_Y_expected.etnf")).unwrap();
    let options = ExecutionOptions {
        threads: 2,
        ..ExecutionOptions::default()
    };
    let mut session_a = runtime.create_session(&model, options.clone()).unwrap();
    let mut session_b = runtime.create_session(&model, options).unwrap();
    let expected_for_a = expected.clone();
    let expected_for_b = expected;
    let inputs_for_a = Arc::clone(&inputs);
    let inputs_for_b = inputs;
    let handle_a = std::thread::spawn(move || {
        for _ in 0..10 {
            let result = session_a.run_named(&inputs_for_a).unwrap();
            assert_close(
                result.output("Y").unwrap().as_f32().unwrap(),
                expected_for_a.as_f32().unwrap(),
                1e-5,
            );
            assert!(result.stats().parallel_jobs >= 1);
        }
        true
    });
    let handle_b = std::thread::spawn(move || {
        for _ in 0..10 {
            let result = session_b.run_named(&inputs_for_b).unwrap();
            assert_close(
                result.output("Y").unwrap().as_f32().unwrap(),
                expected_for_b.as_f32().unwrap(),
                1e-5,
            );
            assert!(result.stats().parallel_jobs >= 1);
        }
        true
    });
    assert!(handle_a.join().unwrap());
    assert!(handle_b.join().unwrap());
}

#[test]
fn p1_benchmark_models_run_and_simd_scalar_agree() {
    let runtime = Runtime::with_defaults().unwrap();
    let cases: [(&str, &str, &str, &str); 4] = [
        (
            "models/p1/p1_bench_medium_mlp.onnx",
            "x",
            "models/p1/p1_bench_medium_mlp_x.etnf",
            "y",
        ),
        (
            "models/p1/p1_bench_multi_op.onnx",
            "x",
            "models/p1/p1_bench_multi_op_x.etnf",
            "y",
        ),
        (
            "models/p1/p1_sensor_classifier.onnx",
            "x",
            "models/p1/p1_bench_sensor_x.etnf",
            "probs",
        ),
        (
            "models/p1/p1_bench_softmax.onnx",
            "x",
            "models/p1/p1_bench_softmax_x.etnf",
            "y",
        ),
    ];
    for (model_file, input_name, input_file, output_name) in cases {
        let model = runtime.load_onnx_file(repo_path(model_file)).unwrap();
        let mut session = runtime
            .create_session_with_simd(&model, ExecutionOptions::default(), SimdMode::Scalar)
            .unwrap();
        let result = session
            .run_named(&named(&[(input_name, input_file)]))
            .unwrap();
        let scalar_output = result
            .output(output_name)
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();
        let mut simd_session = runtime.create_session_default(&model).unwrap();
        let simd_result = simd_session
            .run_named(&named(&[(input_name, input_file)]))
            .unwrap();
        let simd_output = simd_result.output(output_name).unwrap().as_f32().unwrap();
        assert_close(simd_output, &scalar_output, 1e-5);
        // Every expected output shape is tracked by the model's output specs.
        let output_spec = simd_session
            .output_specs()
            .iter()
            .find(|spec| spec.name == output_name)
            .unwrap();
        assert_eq!(
            simd_result.output(output_name).unwrap().shape(),
            &output_spec.shape
        );
        assert_eq!(simd_result.output(output_name).unwrap().dtype(), DType::F32);
        let _ = Shape::new([1]).unwrap();
    }
}
