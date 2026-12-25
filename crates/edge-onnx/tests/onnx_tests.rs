// SPDX-License-Identifier: Apache-2.0
use edge_core::{DType, Error, RuntimeConfig, Shape};
use edge_onnx::{
    import_onnx_bytes, import_onnx_file, OnnxLimits, MAX_IR_VERSION, MAX_OPSET_VERSION,
    MIN_IR_VERSION, MIN_OPSET_VERSION, SUPPORTED_OPERATORS,
};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

#[test]
fn version_and_operator_support_constants_are_explicit() {
    assert_eq!(MIN_OPSET_VERSION, 13);
    assert_eq!(MAX_OPSET_VERSION, 28);
    assert_eq!(MIN_IR_VERSION, 4);
    assert_eq!(MAX_IR_VERSION, 14);
    assert_eq!(
        SUPPORTED_OPERATORS,
        [
            "Add",
            "Mul",
            "MatMul",
            "Relu",
            "Sigmoid",
            "Softmax",
            "Identity",
            "Reshape",
            "Transpose",
            "Flatten",
            "Concat",
            "Gemm",
            "ReduceMean",
            "GlobalAveragePool",
        ]
    );
    let limits = OnnxLimits::default();
    let config = RuntimeConfig::default();
    let from_config = OnnxLimits::from(&config);
    assert_eq!(limits, from_config);
    assert_eq!(limits.max_model_bytes, config.max_model_bytes);
    assert_eq!(limits.max_tensor_bytes, config.max_tensor_bytes);
    assert_eq!(limits.max_nodes, config.max_nodes);
    assert_eq!(limits.max_values, config.max_values);
}

#[test]
fn positive_models_import_with_metadata_and_canonical_operator_names() {
    let limits = OnnxLimits::default();
    let tiny = import_onnx_file(repo_path("models/tiny_mlp.onnx"), &limits).unwrap();
    assert_eq!(tiny.ir_version(), 10);
    assert_eq!(tiny.opset_version(), 17);
    assert_eq!(tiny.producer_name(), "Edge-AI-Runtime-fixtures");
    assert_eq!(tiny.graph().name(), "tiny_mlp_graph");
    assert!(tiny.graph().is_resolved());
    assert_eq!(tiny.graph().nodes().len(), 6);
    assert_eq!(tiny.graph().inputs().len(), 1);
    assert_eq!(tiny.graph().outputs().len(), 1);
    assert_eq!(tiny.graph().nodes()[2].op_type(), "ReLU");
    assert_eq!(
        tiny.graph()
            .value(tiny.graph().inputs()[0])
            .unwrap()
            .shape(),
        Some(&Shape::new([1, 4]).unwrap())
    );
    assert_eq!(
        tiny.graph()
            .value(tiny.graph().outputs()[0])
            .unwrap()
            .shape(),
        Some(&Shape::new([1, 3]).unwrap())
    );
    assert_eq!(
        tiny.graph()
            .value_by_name("w1")
            .unwrap()
            .constant()
            .unwrap()
            .dtype(),
        DType::F32
    );
    assert!(tiny.graph().value_by_name("missing").is_none());

    let bytes = fs::read(repo_path("models/tiny_mlp_v28.onnx")).unwrap();
    let newest = import_onnx_bytes(&bytes, &limits).unwrap();
    assert_eq!(newest.ir_version(), 14);
    assert_eq!(newest.opset_version(), 28);
    assert_eq!(newest.graph().nodes().len(), 6);
    assert_eq!(newest.graph().values().len(), 11);
}

#[test]
fn constant_nodes_are_folded_and_initializers_are_retained() {
    let imported = import_onnx_file(
        repo_path("models/constant_branch.onnx"),
        &OnnxLimits::default(),
    )
    .unwrap();
    let graph = imported.graph();
    assert_eq!(graph.nodes().len(), 3);
    assert_eq!(graph.values().len(), 7);
    assert_eq!(graph.inputs().len(), 1);
    assert_eq!(graph.outputs().len(), 3);
    assert_eq!(graph.nodes()[0].op_type(), "Mul");
    assert_eq!(graph.nodes()[1].op_type(), "Add");
    assert_eq!(graph.nodes()[2].op_type(), "Identity");
    assert!(graph
        .nodes()
        .iter()
        .all(|node| node.name() != "constant_bias"));
    let half = graph.value_by_name("half").unwrap();
    assert_eq!(half.shape(), Some(&Shape::scalar()));
    assert_eq!(half.constant().unwrap().as_f32().unwrap(), &[0.5]);
    let label = graph.value_by_name("label").unwrap();
    assert_eq!(label.dtype(), Some(DType::I64));
    assert_eq!(label.constant().unwrap().as_i64().unwrap(), &[7]);
    let bias = graph.value_by_name("bias").unwrap();
    assert_eq!(bias.shape(), Some(&Shape::new([2, 2]).unwrap()));
    assert_eq!(
        bias.constant().unwrap().as_f32().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );

    let into_graph = imported.into_graph();
    assert_eq!(into_graph.name(), "constant_branch_graph");
    assert!(into_graph.is_resolved());
}

#[test]
fn importer_enforces_context_specific_resource_limits() {
    let tiny_path = repo_path("models/tiny_mlp.onnx");
    let limits = OnnxLimits {
        max_model_bytes: 32,
        ..OnnxLimits::default()
    };
    let error = import_onnx_file(&tiny_path, &limits).unwrap_err();
    assert!(matches!(error, Error::Format(_)));
    assert!(error.to_string().contains("max_model_bytes"));
    assert!(matches!(
        import_onnx_bytes(&fs::read(&tiny_path).unwrap(), &limits),
        Err(Error::Format(_))
    ));

    let limits = OnnxLimits {
        max_nodes: 3,
        ..OnnxLimits::default()
    };
    let error = import_onnx_file(&tiny_path, &limits).unwrap_err();
    assert!(error.to_string().contains("max_nodes"));

    let limits = OnnxLimits {
        max_values: 5,
        ..OnnxLimits::default()
    };
    let error = import_onnx_file(&tiny_path, &limits).unwrap_err();
    assert!(error.to_string().contains("max_values"));

    let limits = OnnxLimits {
        max_tensor_bytes: 32,
        ..OnnxLimits::default()
    };
    let error = import_onnx_file(&tiny_path, &limits).unwrap_err();
    assert!(error.to_string().contains("max_tensor_bytes"));

    let limits = OnnxLimits {
        max_nodes: 0,
        ..OnnxLimits::default()
    };
    let error = import_onnx_file(&tiny_path, &limits).unwrap_err();
    assert!(error.to_string().contains("max_nodes 0"));
}

#[test]
fn malformed_and_unsupported_inputs_report_format_errors() {
    let limits = OnnxLimits::default();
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
    for (file, expected) in cases {
        let error = import_onnx_file(repo_path(file), &limits).unwrap_err();
        assert!(matches!(error, Error::Format(_)), "{file}: {error:?}");
        assert!(
            error.to_string().contains(expected),
            "{file}: expected '{expected}', got '{error}'"
        );
    }
    assert!(matches!(
        import_onnx_bytes(&[], &limits),
        Err(Error::Format(_))
    ));
    assert!(matches!(
        import_onnx_bytes(b"not an onnx model", &limits),
        Err(Error::Format(_))
    ));
    let error = import_onnx_file(repo_path("models/no_such.onnx"), &limits).unwrap_err();
    assert!(matches!(error, Error::Io { .. }));
}
