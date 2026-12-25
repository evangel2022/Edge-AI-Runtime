// SPDX-License-Identifier: Apache-2.0
use edge_backend_cpu::CpuBackend;
use edge_runtime::{
    read_tensor_file, Attributes, DType, ExecutionOptions, Graph, Runtime, Session, Shape,
    SimdMode, Tensor,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn tiny_model(runtime: &Runtime) -> edge_runtime::Model {
    runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap()
}

fn tiny_tensor() -> Tensor {
    read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap()
}

#[test]
fn shared_input_execution_matches_owned_and_avoids_deep_clone() {
    let runtime = Runtime::with_defaults().unwrap();
    let model = tiny_model(&runtime);
    let mut owned_session = runtime
        .create_session(&model, ExecutionOptions::default())
        .unwrap();
    let mut owned: BTreeMap<String, Tensor> = BTreeMap::new();
    owned.insert("x".into(), tiny_tensor());
    let expected = owned_session.run_named(&owned).unwrap();

    let mut shared_session = runtime
        .create_session(&model, ExecutionOptions::default())
        .unwrap();
    let mut shared: BTreeMap<String, Arc<Tensor>> = BTreeMap::new();
    shared.insert("x".into(), Arc::new(tiny_tensor()));
    let actual = shared_session.run_named_shared(&shared).unwrap();
    assert_eq!(
        actual.output("y").unwrap().as_f32().unwrap(),
        expected.output("y").unwrap().as_f32().unwrap()
    );
    // The caller's Arc stays uniquely owned by our map plus the session's
    // temporary reference count only during run (no deep Tensor clone retained).
    assert_eq!(Arc::strong_count(shared.get("x").unwrap()), 1);
    // Shared path preserves validation errors.
    let missing: BTreeMap<String, Arc<Tensor>> = BTreeMap::new();
    let error = shared_session.run_named_shared(&missing).unwrap_err();
    assert!(error.to_string().contains("missing input 'x'"));
}

#[test]
fn shared_path_copies_noncontiguous_input_once_and_reports_it() {
    let runtime = Runtime::with_defaults().unwrap();
    let mut graph = Graph::new("noncontiguous_input");
    let x = graph
        .add_input("x", DType::F32, Shape::new([2, 2]).unwrap())
        .unwrap();
    let y = graph
        .add_node_single("ReLU", "relu", &[x], "y", Attributes::new())
        .unwrap();
    graph.mark_output(y).unwrap();
    let model = runtime.model_from_graph(graph).unwrap();
    let base = Tensor::from_f32(Shape::new([2, 2]).unwrap(), &[1.0, -2.0, 3.0, -4.0]).unwrap();
    let noncontiguous = base.transpose(&[1, 0]).unwrap();
    assert!(!noncontiguous.is_contiguous());
    let mut shared: BTreeMap<String, Arc<Tensor>> = BTreeMap::new();
    shared.insert("x".into(), Arc::new(noncontiguous));
    let mut session = runtime
        .create_session(&model, ExecutionOptions::default())
        .unwrap();
    let result = session.run_named_shared(&shared).unwrap();
    assert_eq!(result.stats().noncontiguous_inputs, 1);
    assert_eq!(
        result.output("y").unwrap().as_f32().unwrap(),
        &[1.0, 3.0, 0.0, 0.0]
    );
}

#[test]
fn session_simd_active_matches_detected_backend_and_scalar_mode() {
    let runtime = Runtime::with_defaults().unwrap();
    let model = tiny_model(&runtime);
    let auto = runtime.create_session_default(&model).unwrap();
    assert_eq!(auto.simd_active(), CpuBackend::new().unwrap().simd_active());
    assert_eq!(auto.simd_mode(), SimdMode::Auto);
    let scalar = runtime
        .create_session_with_simd(&model, ExecutionOptions::default(), SimdMode::Scalar)
        .unwrap();
    assert!(!scalar.simd_active());
    assert_eq!(scalar.simd_mode(), SimdMode::Scalar);
    // P3 memory report with precomputed input bytes equals the map-based report.
    let mut inputs = BTreeMap::new();
    inputs.insert("x".to_string(), tiny_tensor());
    let mut session: Session = runtime.create_session_default(&model).unwrap();
    let result = session.run_named(&inputs).unwrap();
    let by_map = session.memory_report(&inputs, &result);
    let by_bytes = session.memory_report_for_input_bytes(16, &result);
    assert_eq!(by_map, by_bytes);
}
