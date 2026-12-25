// SPDX-License-Identifier: Apache-2.0
use edge_runtime::{
    decode_tensor, encode_tensor, read_tensor_file, write_tensor_file, AttributeValue, Attributes,
    DType, Error, ExecutionOptions, Graph, Runtime, Session, Shape, Tensor, TensorSpec,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn shape(dims: &[usize]) -> Shape {
    Shape::new(dims).unwrap()
}

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let difference = (actual - expected).abs();
        assert!(
            difference <= tolerance || (actual.is_nan() && expected.is_nan()),
            "index {index}: actual {actual}, expected {expected}, difference {difference}"
        );
    }
}

fn inputs(pairs: &[(&str, Tensor)]) -> BTreeMap<String, Tensor> {
    pairs
        .iter()
        .map(|(name, tensor)| ((*name).to_string(), tensor.clone()))
        .collect()
}

fn softmax_attrs() -> Attributes {
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(-1));
    attributes
}

fn native_mlp_graph() -> (Graph, Vec<f32>) {
    let weights1: Vec<f32> = (0..32)
        .map(|index| ((index as f32) * 0.37).sin() * 0.5)
        .collect();
    let bias1: Vec<f32> = (0..8).map(|index| (index as f32 - 3.5) * 0.05).collect();
    let weights2: Vec<f32> = (0..24)
        .map(|index| ((index as f32) * 0.23).cos() * 0.4)
        .collect();
    let bias2 = vec![0.1, -0.05, 0.2];
    let input = vec![0.5, -1.0, 2.0, 0.25];

    let mut graph = Graph::new("native_mlp");
    let x = graph.add_input("x", DType::F32, shape(&[1, 4])).unwrap();
    let w1 = graph
        .add_constant("w1", Tensor::from_f32(shape(&[4, 8]), &weights1).unwrap())
        .unwrap();
    let b1 = graph
        .add_constant("b1", Tensor::from_f32(shape(&[8]), &bias1).unwrap())
        .unwrap();
    let w2 = graph
        .add_constant("w2", Tensor::from_f32(shape(&[8, 3]), &weights2).unwrap())
        .unwrap();
    let b2 = graph
        .add_constant("b2", Tensor::from_f32(shape(&[3]), &bias2).unwrap())
        .unwrap();
    let hidden0 = graph
        .add_node_single("MatMul", "mm1", &[x, w1], "hidden0", Attributes::new())
        .unwrap();
    let hidden1 = graph
        .add_node_single("Add", "bias1", &[hidden0, b1], "hidden1", Attributes::new())
        .unwrap();
    let hidden2 = graph
        .add_node_single("ReLU", "relu", &[hidden1], "hidden2", Attributes::new())
        .unwrap();
    let logits = graph
        .add_node_single("MatMul", "mm2", &[hidden2, w2], "logits", Attributes::new())
        .unwrap();
    let shifted = graph
        .add_node_single("Add", "bias2", &[logits, b2], "shifted", Attributes::new())
        .unwrap();
    let y = graph
        .add_node_single("Softmax", "softmax", &[shifted], "y", softmax_attrs())
        .unwrap();
    graph.mark_output(y).unwrap();
    (graph, input)
}

fn native_mlp_reference(input: &[f32]) -> Vec<f32> {
    let weights1: Vec<f64> = (0..32)
        .map(|index| (((index as f32) * 0.37).sin() * 0.5) as f64)
        .collect();
    let bias1: Vec<f64> = (0..8)
        .map(|index| ((index as f32 - 3.5) * 0.05) as f64)
        .collect();
    let weights2: Vec<f64> = (0..24)
        .map(|index| (((index as f32) * 0.23).cos() * 0.4) as f64)
        .collect();
    let bias2 = [0.1f64, -0.05, 0.2];
    let mut hidden = [0.0f64; 8];
    for column in 0..8 {
        let mut value = bias1[column];
        for row in 0..4 {
            value += input[row] as f64 * weights1[row * 8 + column];
        }
        hidden[column] = value.max(0.0);
    }
    let mut logits = [0.0f64; 3];
    for column in 0..3 {
        let mut value = bias2[column];
        for row in 0..8 {
            value += hidden[row] * weights2[row * 3 + column];
        }
        logits[column] = value;
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<f64> = logits.iter().map(|value| (value - maximum).exp()).collect();
    let sum: f64 = exponentials.iter().sum();
    exponentials
        .iter()
        .map(|value| (value / sum) as f32)
        .collect()
}

fn compare_tensor(actual: &Tensor, expected: &Tensor, tolerance: f32) {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.shape(), expected.shape());
    match expected.dtype() {
        DType::F32 => approx(
            actual.as_f32().unwrap(),
            expected.as_f32().unwrap(),
            tolerance,
        ),
        DType::I32 => assert_eq!(actual.as_i32().unwrap(), expected.as_i32().unwrap()),
        DType::I64 => assert_eq!(actual.as_i64().unwrap(), expected.as_i64().unwrap()),
        DType::U8 => assert_eq!(actual.as_u8().unwrap(), expected.as_u8().unwrap()),
    }
}

#[test]
fn native_mlp_matches_an_independent_scalar_reference_and_reuses_workspace() {
    let runtime = Runtime::with_defaults().unwrap();
    assert_eq!(runtime.backend_name(), "cpu");
    assert_eq!(runtime.device(), "cpu-sequential");
    assert_eq!(runtime.operator_names().len(), 14);
    let (graph, input_values) = native_mlp_graph();
    let model = runtime.model_from_graph(graph).unwrap();
    let info = model.info();
    assert_eq!(info.format, "native-graph");
    assert_eq!(info.node_count, 6);
    assert_eq!(info.inputs.len(), 1);
    assert_eq!(info.outputs.len(), 1);
    assert!(model.onnx_metadata().is_none());
    let expected = native_mlp_reference(&input_values);
    let mut session = runtime.create_session_default(&model).unwrap();
    assert_eq!(session.node_count(), 6);
    assert_eq!(session.input_specs()[0].name, "x");
    assert_eq!(session.output_specs()[0].shape, shape(&[1, 3]));
    assert_eq!(session.configured_workspace_limit(), 128 * 1024 * 1024);
    assert_eq!(session.pool_stats().in_use_bytes, 0);
    assert_eq!(session.pool_stats().reserved_bytes, 0);

    let input = Tensor::from_f32(shape(&[1, 4]), &input_values).unwrap();
    let named = inputs(&[("x", input.clone())]);
    let first = session.run_named(&named).unwrap();
    approx(
        first.output("y").unwrap().as_f32().unwrap(),
        &expected,
        1e-5,
    );
    let stats = first.stats();
    assert_eq!(stats.nodes_executed, 6);
    assert_eq!(stats.node_timings.len(), 6);
    assert_eq!(stats.node_timings[0].node_name, "mm1");
    assert_eq!(stats.node_timings[5].node_name, "softmax");
    assert_eq!(stats.threads, 1);
    assert_eq!(stats.output_copies, 1);
    assert_eq!(stats.workspace.in_use_bytes_at_end, 0);
    assert_eq!(stats.workspace.allocations, 6);
    assert!(stats.workspace.peak_in_use_bytes >= 64);
    let after_first = session.pool_stats();
    assert_eq!(after_first.in_use_bytes, 0);
    assert!(after_first.reserved_bytes > 0);
    assert_eq!(
        after_first.peak_in_use_bytes,
        stats.workspace.peak_in_use_bytes
    );

    let second = session.run_named(&named).unwrap();
    approx(
        second.output("y").unwrap().as_f32().unwrap(),
        &expected,
        1e-5,
    );
    let reuse = &second.stats().workspace;
    assert_eq!(reuse.in_use_bytes_at_end, 0);
    assert_eq!(reuse.reservations, 0);
    assert!(reuse.reuses >= 1);
    assert_eq!(
        session.pool_stats().reserved_bytes,
        after_first.reserved_bytes
    );

    // The first result owns its storage and must not change on later runs.
    let first_output = first.output("y").unwrap().as_f32().unwrap().to_vec();
    let altered = Tensor::from_f32(shape(&[1, 4]), &[-0.5, 0.25, 1.0, -1.5]).unwrap();
    let third = session.run(vec![("x".to_string(), altered)]).unwrap();
    approx(
        first.output("y").unwrap().as_f32().unwrap(),
        &first_output,
        0.0,
    );
    assert_ne!(
        third.output("y").unwrap().as_f32().unwrap(),
        &first_output[..]
    );
    assert_eq!(session.pool_stats().in_use_bytes, 0);
    assert_eq!(third.stats().output_copies, 1);
}

#[test]
fn onnx_tiny_mlp_matches_ort_reference_and_survives_repeated_runs() {
    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap();
    let info = model.info();
    assert_eq!(info.format, "onnx");
    assert_eq!(info.onnx.as_ref().unwrap().opset_version, 17);
    assert_eq!(info.node_count, 6);
    assert_eq!(info.inputs[0].name, "x");
    assert_eq!(info.outputs[0].name, "y");
    let mut session = runtime.create_session_default(&model).unwrap();
    let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
    let expected = read_tensor_file(repo_path("models/tiny_mlp_expected.etnf")).unwrap();
    let first = session.run_named(&inputs(&[("x", input.clone())])).unwrap();
    compare_tensor(first.output("y").unwrap(), &expected, 1e-5);
    assert_eq!(first.stats().nodes_executed, 6);
    assert_eq!(first.stats().workspace.in_use_bytes_at_end, 0);
    let first_values = first.output("y").unwrap().as_f32().unwrap().to_vec();
    let reserved = session.pool_stats().reserved_bytes;
    for _ in 0..200 {
        let result = session.run_named(&inputs(&[("x", input.clone())])).unwrap();
        compare_tensor(result.output("y").unwrap(), &expected, 1e-5);
        assert_eq!(result.stats().workspace.in_use_bytes_at_end, 0);
        assert_eq!(result.stats().nodes_executed, 6);
    }
    assert_eq!(session.pool_stats().reserved_bytes, reserved);
    assert_eq!(session.pool_stats().in_use_bytes, 0);
    assert!(session.pool_stats().reuses > 0);
    assert_eq!(
        first.output("y").unwrap().as_f32().unwrap(),
        &first_values[..]
    );

    let input_b = read_tensor_file(repo_path("models/tiny_mlp_input_b.etnf")).unwrap();
    let expected_b = read_tensor_file(repo_path("models/tiny_mlp_expected_b.etnf")).unwrap();
    let result_b = session.run_named(&inputs(&[("x", input_b)])).unwrap();
    compare_tensor(result_b.output("y").unwrap(), &expected_b, 1e-5);
    assert_ne!(
        result_b.output("y").unwrap().as_f32().unwrap(),
        &first_values[..]
    );
}

fn compare_fixture(
    model_path: &str,
    input_files: &[(&str, &str)],
    output_files: &[(&str, &str)],
    extra_checks: impl FnOnce(&edge_runtime::ExecutionResult),
) {
    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime.load_onnx_file(repo_path(model_path)).unwrap();
    let mut session = runtime.create_session_default(&model).unwrap();
    let mut named = BTreeMap::new();
    for (name, file) in input_files {
        named.insert(
            (*name).to_string(),
            read_tensor_file(repo_path(file)).unwrap(),
        );
    }
    let result = session.run_named(&named).unwrap();
    assert_eq!(result.stats().workspace.in_use_bytes_at_end, 0);
    for (name, file) in output_files {
        let expected = read_tensor_file(repo_path(file)).unwrap();
        let actual = result.output(name).unwrap();
        compare_tensor(actual, &expected, 1e-5);
    }
    extra_checks(&result);
}

#[test]
fn all_positive_onnx_fixtures_match_their_ort_reference() {
    compare_fixture(
        "models/ops_showcase.onnx",
        &[("a", "models/ops_a.etnf"), ("b", "models/ops_b.etnf")],
        &[
            ("copied", "models/ops_copied_expected.etnf"),
            ("probs", "models/ops_probs_expected.etnf"),
        ],
        |result| {
            assert_eq!(result.outputs().len(), 2);
            assert_eq!(result.stats().nodes_executed, 6);
            assert_eq!(
                result.output("copied").unwrap().as_f32().unwrap(),
                result.output("probs").unwrap().as_f32().unwrap()
            );
        },
    );
    compare_fixture(
        "models/constant_branch.onnx",
        &[("x", "models/const_x.etnf")],
        &[
            ("out", "models/const_out_expected.etnf"),
            ("label", "models/const_label_expected.etnf"),
        ],
        |result| {
            // Constant nodes are folded to values, so only the three compute
            // nodes appear in the execution plan.
            assert_eq!(result.stats().nodes_executed, 3);
            assert_eq!(result.stats().node_timings.len(), 3);
            assert_eq!(result.output("half").unwrap().as_f32().unwrap(), &[0.5]);
            assert_eq!(result.output("label").unwrap().as_i64().unwrap(), &[7]);
            assert_eq!(result.outputs().len(), 3);
        },
    );
    compare_fixture(
        "models/integers.onnx",
        &[
            ("x", "models/ints_x.etnf"),
            ("y", "models/ints_y.etnf"),
            ("flags", "models/ints_flags.etnf"),
        ],
        &[
            ("out_i32", "models/ints_out_i32_expected.etnf"),
            ("out_u8", "models/ints_out_u8_expected.etnf"),
        ],
        |result| {
            assert_eq!(result.stats().nodes_executed, 5);
            assert_eq!(result.output("out_i32").unwrap().dtype(), DType::I32);
            assert_eq!(result.output("out_u8").unwrap().dtype(), DType::U8);
        },
    );
    compare_fixture(
        "models/opset13_identity.onnx",
        &[("x", "models/opset13_input.etnf")],
        &[("y", "models/opset13_expected.etnf")],
        |result| assert_eq!(result.stats().nodes_executed, 1),
    );
    compare_fixture(
        "models/i64_identity.onnx",
        &[("x", "models/i64_input.etnf")],
        &[("y", "models/i64_expected.etnf")],
        |result| {
            assert_eq!(result.output("y").unwrap().dtype(), DType::I64);
            assert_eq!(result.stats().nodes_executed, 1);
        },
    );
    compare_fixture(
        "models/tiny_mlp_v28.onnx",
        &[("x", "models/tiny_mlp_input.etnf")],
        &[("y", "models/tiny_mlp_v28_expected.etnf")],
        |result| {
            assert_eq!(result.stats().nodes_executed, 6);
            let sum: f32 = result.output("y").unwrap().as_f32().unwrap().iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        },
    );
}

#[test]
fn onnx_negative_fixtures_fail_for_the_documented_reason() {
    let runtime = Runtime::with_defaults().unwrap();
    let cases = [
        ("models/dynamic_shape.onnx", "dynamic dimension 'batch'"),
        (
            "models/unsupported_abs.onnx",
            "unsupported ONNX operator 'Abs'",
        ),
        (
            "models/unsupported_opset12.onnx",
            "supported range is 13..=28",
        ),
        (
            "models/unsupported_f64.onnx",
            "data type 11 is not supported",
        ),
        ("models/malformed_truncated.onnx", "truncated"),
        ("models/malformed_bad_wire.onnx", "wire type 7"),
        ("models/external_data.onnx", "external ONNX data"),
    ];
    for (file, expected_message) in cases {
        let error = runtime.load_onnx_file(repo_path(file)).unwrap_err();
        assert!(
            matches!(error, Error::Format(_)),
            "{file} returned unexpected error {error:?}"
        );
        assert!(
            error.to_string().contains(expected_message),
            "{file}: expected message containing '{expected_message}', got '{error}'"
        );
    }
    assert!(matches!(
        runtime.load_onnx_file(repo_path("models/does_not_exist.onnx")),
        Err(Error::Io { .. })
    ));
    let truncated = fs::read(repo_path("models/tiny_mlp.onnx")).unwrap();
    let error = runtime
        .load_onnx_bytes(&truncated[..truncated.len() / 2])
        .unwrap_err();
    assert!(matches!(error, Error::Format(_)));
}

#[test]
fn model_and_runtime_limits_are_enforced() {
    let config = edge_runtime::RuntimeConfig {
        max_model_bytes: 32,
        ..edge_runtime::RuntimeConfig::default()
    };
    let runtime = Runtime::new(config).unwrap();
    let error = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap_err();
    assert!(matches!(error, Error::Format(_)));
    assert!(error.to_string().contains("max_model_bytes"));
    let config = edge_runtime::RuntimeConfig {
        max_nodes: 2,
        ..edge_runtime::RuntimeConfig::default()
    };
    let runtime = Runtime::new(config).unwrap();
    let error = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap_err();
    assert!(matches!(error, Error::Format(_)));
    assert!(error.to_string().contains("max_nodes"));
    let config = edge_runtime::RuntimeConfig {
        default_workspace_bytes: 0,
        ..edge_runtime::RuntimeConfig::default()
    };
    assert!(matches!(
        Runtime::new(config),
        Err(Error::InvalidArgument(_))
    ));

    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap();
    let options = ExecutionOptions {
        threads: 0,
        ..ExecutionOptions::default()
    };
    assert!(matches!(
        runtime.create_session(&model, options),
        Err(Error::InvalidArgument(_))
    ));
    let options = ExecutionOptions {
        threads: 257,
        ..ExecutionOptions::default()
    };
    assert!(matches!(
        runtime.create_session(&model, options),
        Err(Error::InvalidArgument(_))
    ));
    let options = ExecutionOptions {
        workspace_limit_bytes: Some(1),
        ..ExecutionOptions::default()
    };
    let mut session = runtime.create_session(&model, options).unwrap();
    let error = session
        .run_named(&inputs(&[(
            "x",
            read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap(),
        )]))
        .unwrap_err();
    assert!(matches!(error, Error::Execution { .. }));
    assert!(error.to_string().contains("allocation failed"));
    assert_eq!(session.pool_stats().in_use_bytes, 0);
    let mut healthy = runtime.create_session_default(&model).unwrap();
    let result = healthy
        .run_named(&inputs(&[(
            "x",
            read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap(),
        )]))
        .unwrap();
    assert_eq!(result.stats().nodes_executed, 6);
}

#[test]
fn sessions_validate_inputs_convert_layouts_and_remain_usable() {
    let runtime = Runtime::with_defaults().unwrap();
    let mut graph = Graph::new("layout_identity");
    let x = graph.add_input("x", DType::F32, shape(&[3, 2])).unwrap();
    let y = graph
        .add_node_single("Identity", "copy", &[x], "y", Attributes::new())
        .unwrap();
    graph.mark_output(y).unwrap();
    let model = runtime.model_from_graph(graph).unwrap();
    let mut session = runtime.create_session_default(&model).unwrap();
    let valid = Tensor::zeros(shape(&[3, 2]), DType::F32).unwrap();

    assert!(matches!(
        session.run_named(&BTreeMap::new()),
        Err(Error::InvalidArgument(_))
    ));
    let error = session
        .run_named(&inputs(&[("x", valid.clone()), ("extra", valid.clone())]))
        .unwrap_err();
    assert!(error.to_string().contains("unexpected input 'extra'"));
    assert!(matches!(
        session.run_named(&inputs(&[(
            "x",
            Tensor::zeros(shape(&[3, 2]), DType::I32).unwrap()
        )])),
        Err(Error::UnsupportedDataType(_))
    ));
    assert!(matches!(
        session.run_named(&inputs(&[(
            "x",
            Tensor::zeros(shape(&[2, 3]), DType::F32).unwrap()
        )])),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        session.run(vec![
            ("x".into(), valid.clone()),
            ("x".into(), valid.clone()),
        ]),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(session.pool_stats().in_use_bytes, 0);

    let base = Tensor::from_f32(shape(&[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let transposed = base.transpose(&[1, 0]).unwrap();
    let mut transposed_inputs = BTreeMap::new();
    transposed_inputs.insert("x".to_string(), transposed);
    let result = session.run_named(&transposed_inputs).unwrap();
    approx(
        result.output("y").unwrap().as_f32().unwrap(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        0.0,
    );
    assert_eq!(result.stats().noncontiguous_inputs, 1);
    assert_eq!(result.stats().workspace.in_use_bytes_at_end, 0);
    let result = session.run_named(&inputs(&[("x", valid.clone())])).unwrap();
    approx(
        result.output("y").unwrap().as_f32().unwrap(),
        &[0.0; 6],
        0.0,
    );

    let options = ExecutionOptions {
        profile: false,
        ..ExecutionOptions::default()
    };
    let mut quiet = runtime.create_session(&model, options).unwrap();
    let result = quiet.run_named(&inputs(&[("x", valid)])).unwrap();
    assert!(result.stats().node_timings.is_empty());
    assert_eq!(result.stats().total_op_elapsed_ns, 0);
    assert!(!result.stats().profile_enabled);
    assert_eq!(result.stats().nodes_executed, 1);
}

#[test]
fn runtime_objects_are_send_and_sessions_can_run_on_worker_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<Runtime>();
    assert_send_sync::<edge_runtime::Model>();
    assert_send::<Session>();
    assert_send_sync::<Tensor>();
    assert_send_sync::<TensorSpec>();

    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap();
    let mut session = runtime.create_session_default(&model).unwrap();
    let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
    let expected = read_tensor_file(repo_path("models/tiny_mlp_expected.etnf")).unwrap();
    let handle = std::thread::spawn(move || {
        let result = session.run_named(&inputs(&[("x", input)])).unwrap();
        (
            result.output("y").unwrap().clone(),
            session.pool_stats().in_use_bytes,
        )
    });
    let (output, in_use) = handle.join().unwrap();
    assert_eq!(in_use, 0);
    compare_tensor(&output, &expected, 1e-5);
}

fn temporary_path(label: &str) -> PathBuf {
    let directory = repo_path(".cache/test-tmp");
    fs::create_dir_all(&directory).unwrap();
    directory.join(format!("{label}_{}.etnf", std::process::id()))
}

#[test]
fn etnf_round_trip_all_dtypes_layouts_and_corruption_detection() {
    let tensors = [
        Tensor::from_f32(shape(&[2, 2]), &[1.0, -2.0, 0.5, 4.0]).unwrap(),
        Tensor::from_i32(shape(&[3]), &[i32::MIN, 0, i32::MAX]).unwrap(),
        Tensor::from_i64(shape(&[]), &[i64::MIN]).unwrap(),
        Tensor::from_u8(shape(&[2, 0]), &[]).unwrap(),
        Tensor::from_f32(shape(&[0]), &[]).unwrap(),
    ];
    for (index, tensor) in tensors.iter().enumerate() {
        let bytes = encode_tensor(tensor).unwrap();
        assert_eq!(&bytes[..4], b"ETNF");
        let decoded = decode_tensor(&bytes).unwrap();
        compare_tensor(&decoded, tensor, 0.0);
        let path = temporary_path(&format!("round_trip_{index}"));
        write_tensor_file(&path, tensor).unwrap();
        let from_file = read_tensor_file(&path).unwrap();
        compare_tensor(&from_file, tensor, 0.0);
        fs::remove_file(path).unwrap();
    }

    let base = Tensor::from_f32(shape(&[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let transposed = base.transpose(&[1, 0]).unwrap();
    let decoded = decode_tensor(&encode_tensor(&transposed).unwrap()).unwrap();
    assert_eq!(decoded.as_f32().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let valid = encode_tensor(&tensors[0]).unwrap();
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(matches!(decode_tensor(&bad_magic), Err(Error::Format(_))));
    let mut bad_version = valid.clone();
    bad_version[4] = 2;
    assert!(matches!(decode_tensor(&bad_version), Err(Error::Format(_))));
    let mut reserved = valid.clone();
    reserved[7] = 1;
    assert!(matches!(decode_tensor(&reserved), Err(Error::Format(_))));
    let mut bad_dtype = valid.clone();
    bad_dtype[6] = 99;
    assert!(matches!(decode_tensor(&bad_dtype), Err(Error::Format(_))));
    assert!(matches!(
        decode_tensor(&valid[..valid.len() - 1]),
        Err(Error::Format(_))
    ));
    assert!(matches!(decode_tensor(&[]), Err(Error::Format(_))));
    let mut bad_length = valid.clone();
    let length_position = 12 + 2 * 8;
    bad_length[length_position..length_position + 8].copy_from_slice(&999u64.to_le_bytes());
    assert!(matches!(decode_tensor(&bad_length), Err(Error::Format(_))));
    assert!(matches!(
        read_tensor_file(temporary_path("missing")),
        Err(Error::Io { .. })
    ));
}

#[test]
fn model_from_graph_validates_and_reports_metadata() {
    let runtime = Runtime::with_defaults().unwrap();
    let mut invalid = Graph::new("invalid");
    let x = invalid.add_input("x", DType::F32, shape(&[2])).unwrap();
    let y = invalid
        .add_node_single("ReLU", "relu", &[x], "y", Attributes::new())
        .unwrap();
    invalid.mark_output(y).unwrap();
    let model = runtime.model_from_graph(invalid).unwrap();
    assert_eq!(model.info().format, "native-graph");
    assert_eq!(model.info().inputs.len(), 1);
    assert_eq!(model.info().outputs.len(), 1);
    assert_eq!(model.info().constant_bytes, 0);
    assert_eq!(model.info().node_count, 1);
    assert_eq!(model.info().value_count, 2);
}

#[test]
fn invalid_native_graphs_are_rejected_before_session_compilation() {
    let runtime = Runtime::with_defaults().unwrap();
    let mut graph = Graph::new("unsupported");
    let x = graph.add_input("x", DType::F32, shape(&[2])).unwrap();
    let y = graph
        .add_node_single("Abs", "abs", &[x], "y", Attributes::new())
        .unwrap();
    graph.mark_output(y).unwrap();
    let error = runtime.model_from_graph(graph).unwrap_err();
    assert!(matches!(error, Error::Graph(_)));
    assert!(error.to_string().contains("unsupported operator 'Abs'"));
}
