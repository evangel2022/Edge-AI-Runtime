// SPDX-License-Identifier: Apache-2.0
use edge_runtime::{DType, ExecutionOptions, Runtime, RuntimeConfig, Shape, SimdMode, Tensor};

#[test]
fn p0_struct_literals_and_public_entry_points_remain_source_compatible() {
    // These exhaustive literals are compile-time guards: adding a field to a
    // P0 public config struct would break this test and downstream callers.
    let config = RuntimeConfig {
        max_model_bytes: 64 * 1024 * 1024,
        max_tensor_bytes: 64 * 1024 * 1024,
        default_workspace_bytes: 128 * 1024 * 1024,
        max_nodes: 100_000,
        max_values: 250_000,
    };
    let options = ExecutionOptions {
        threads: 1,
        workspace_limit_bytes: None,
        profile: true,
    };
    let runtime = Runtime::new(config).unwrap();
    // P0 constructor/method names and signatures remain available.
    assert_eq!(runtime.backend_name(), "cpu");
    assert_eq!(runtime.device(), "cpu-sequential");
    assert_eq!(runtime.version(), "0.9.0");
    let model = runtime
        .load_onnx_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny_mlp.onnx"),
        )
        .unwrap();
    let mut session = runtime.create_session(&model, options).unwrap();
    let tensor = Tensor::from_f32(Shape::new([1, 4]).unwrap(), &[0.2, -0.4, 0.7, 0.1]).unwrap();
    let result = session.run(vec![("x".to_string(), tensor)]).unwrap();
    assert_eq!(result.output("y").unwrap().dtype(), DType::F32);
    assert_eq!(result.stats().nodes_executed, 6);

    // P1 additions are opt-in: existing create_session defaults to Auto.
    let default_session = runtime.create_session_default(&model).unwrap();
    assert_eq!(default_session.simd_mode(), SimdMode::Auto);
    let scalar_session = runtime
        .create_session_with_simd(&model, ExecutionOptions::default(), SimdMode::Scalar)
        .unwrap();
    assert_eq!(scalar_session.simd_mode(), SimdMode::Scalar);
}
