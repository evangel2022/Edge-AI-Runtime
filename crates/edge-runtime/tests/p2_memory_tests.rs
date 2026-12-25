// SPDX-License-Identifier: Apache-2.0
use edge_backend_cpu::{detect_platform_features, CpuBackend};
use edge_core::{Error, MemoryBudget};
use edge_runtime::{read_tensor_file, ExecutionOptions, Runtime, RuntimeConfig, Shape, Tensor};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn tiny_inputs() -> BTreeMap<String, Tensor> {
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap(),
    );
    inputs
}

#[test]
fn platform_features_are_runtime_detected_and_consistent_with_backend() {
    let platform = detect_platform_features();
    assert_eq!(platform.os, std::env::consts::OS);
    assert_eq!(platform.arch, std::env::consts::ARCH);
    assert!(
        !platform.rvv,
        "P2 must not claim RVV support without implementation"
    );
    let x86 = edge_backend_cpu::detect_cpu_features();
    if cfg!(target_arch = "x86_64") {
        assert_eq!(platform.avx2, x86.avx2);
        assert_eq!(platform.fma, x86.fma);
        assert!(!platform.neon);
    } else if cfg!(target_arch = "aarch64") {
        assert_eq!(platform.neon, platform.simd_available);
        assert!(!platform.avx2 && !platform.fma);
    } else {
        assert!(!platform.simd_available);
    }
    let auto = CpuBackend::new().unwrap();
    assert_eq!(platform.simd_available, auto.simd_active());
    assert!(platform.note.len() > 10);
}

#[test]
fn memory_budget_maps_to_runtime_config_and_rejects_invalid_or_insufficient_budget() {
    let budget = MemoryBudget::embedded_small();
    let runtime = Runtime::with_memory_budget(budget.clone()).unwrap();
    assert_eq!(runtime.config().max_model_bytes, 4 * 1024 * 1024);
    assert_eq!(runtime.config().default_workspace_bytes, 2 * 1024 * 1024);
    assert_eq!(runtime.memory_budget(), budget);
    let expected = RuntimeConfig {
        max_model_bytes: 4 * 1024 * 1024,
        max_tensor_bytes: 4 * 1024 * 1024,
        default_workspace_bytes: 2 * 1024 * 1024,
        max_nodes: 10_000,
        max_values: 25_000,
    };
    assert_eq!(budget.to_runtime_config(), expected);
    let invalid = MemoryBudget {
        workspace_limit_bytes: 0,
        ..MemoryBudget::default()
    };
    assert!(matches!(
        Runtime::with_memory_budget(invalid),
        Err(Error::InvalidArgument(_))
    ));
    assert!(MemoryBudget::embedded_small().validate().is_ok());

    // Model weight/serialized size budget is enforced by the ONNX loader.
    let too_small_model = MemoryBudget {
        max_model_bytes: 16,
        ..MemoryBudget::embedded_small()
    };
    let runtime = Runtime::with_memory_budget(too_small_model).unwrap();
    let error = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap_err();
    assert!(matches!(
        error,
        Error::OutOfMemory { .. } | Error::Format(_) | Error::InvalidArgument(_)
    ));

    // Workspace budget is a hard per-session limit and fails cleanly.
    let tiny_budget = MemoryBudget {
        workspace_limit_bytes: 1,
        ..MemoryBudget::embedded_small()
    };
    let runtime = Runtime::with_memory_budget(tiny_budget).unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/tiny_mlp.onnx"))
        .unwrap();
    let mut session = runtime
        .create_session(&model, ExecutionOptions::default())
        .unwrap();
    let error = session.run_named(&tiny_inputs()).unwrap_err();
    assert!(matches!(
        error,
        Error::Execution { .. } | Error::OutOfMemory { .. }
    ));
    assert_eq!(session.pool_stats().in_use_bytes, 0);
}

#[test]
fn memory_report_separates_weights_inputs_outputs_workspace_and_worker_stacks() {
    let runtime = Runtime::with_memory_budget(MemoryBudget::embedded_small()).unwrap();
    let model = runtime
        .load_onnx_file(repo_path("models/p1/p1_bench_matmul_large.onnx"))
        .unwrap();
    let inputs = {
        let mut map = BTreeMap::new();
        map.insert(
            "A".to_string(),
            read_tensor_file(repo_path("models/p1/p1_bench_matmul_large_a.etnf")).unwrap(),
        );
        map
    };
    for threads in [1usize, 4] {
        let mut session = runtime
            .create_session(
                &model,
                ExecutionOptions {
                    threads,
                    ..ExecutionOptions::default()
                },
            )
            .unwrap();
        let result = session.run_named(&inputs).unwrap();
        let report = session.memory_report(&inputs, &result);
        assert_eq!(report.model_constant_bytes, model.info().constant_bytes);
        assert_eq!(report.input_bytes, 256 * 256 * 4);
        assert_eq!(report.output_bytes, 256 * 256 * 4);
        assert!(report.workspace_peak_in_use_bytes >= 256 * 256 * 4);
        assert_eq!(report.workspace_configured_limit_bytes, 2 * 1024 * 1024);
        assert_eq!(report.worker_threads, threads);
        assert_eq!(
            report.estimated_worker_stack_bytes,
            if threads == 1 {
                0
            } else {
                threads * 2 * 1024 * 1024
            }
        );
        assert_eq!(
            report.observed_peak_with_worker_stacks_bytes,
            report.model_constant_bytes
                + report.input_bytes
                + report.output_bytes
                + report.workspace_peak_in_use_bytes
                + report.estimated_worker_stack_bytes
        );
        assert!(report.note.contains("excludes"));
    }
    // P2 default budget conversion remains available without changing P1 APIs.
    let default_budget = MemoryBudget::default();
    assert_eq!(
        default_budget,
        MemoryBudget::from_runtime_config(&RuntimeConfig::default())
    );
    let _ = Shape::new([1, 1]).unwrap();
    let _ = Tensor::zeros(Shape::new([0]).unwrap(), edge_core::DType::F32).unwrap();
}
