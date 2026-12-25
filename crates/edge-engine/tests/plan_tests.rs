// SPDX-License-Identifier: Apache-2.0
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_engine::{
    Backend, ExecutionOptions, ExecutionPlan, Kernel, KernelContext, KernelRegistry,
};
use edge_graph::Graph;
use edge_ops::{Attributes, OperatorDefinition, OperatorRegistry, TensorInfo};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct TestBackend {
    kernels: KernelRegistry,
}

impl TestBackend {
    fn new(kernels: KernelRegistry) -> Self {
        Self { kernels }
    }
}

impl Backend for TestBackend {
    fn name(&self) -> &'static str {
        "test-backend"
    }

    fn device(&self) -> &'static str {
        "simulated"
    }

    fn kernels(&self) -> &KernelRegistry {
        &self.kernels
    }
}

struct IdentityKernel;

impl Kernel for IdentityKernel {
    fn name(&self) -> &'static str {
        "test-identity"
    }

    fn execute(
        &self,
        _context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        outputs[0].copy_from(&inputs[0])
    }
}

#[derive(Default)]
struct ReluTestKernel {
    fail_once: AtomicBool,
    panic_once: AtomicBool,
}

impl ReluTestKernel {
    fn new() -> Self {
        Self::default()
    }

    fn failing() -> Self {
        Self {
            fail_once: AtomicBool::new(true),
            panic_once: AtomicBool::new(false),
        }
    }

    fn panicking() -> Self {
        Self {
            fail_once: AtomicBool::new(false),
            panic_once: AtomicBool::new(true),
        }
    }
}

impl Kernel for ReluTestKernel {
    fn name(&self) -> &'static str {
        "test-relu"
    }

    fn execute(
        &self,
        _context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        if self.panic_once.swap(false, Ordering::SeqCst) {
            panic!("injected panic");
        }
        if self.fail_once.swap(false, Ordering::SeqCst) {
            return Err(Error::Operator("injected failure".into()));
        }
        let source = inputs[0].as_f32()?;
        let target = outputs[0].as_f32_mut()?;
        for (value, slot) in source.iter().zip(target) {
            *slot = value.max(0.0);
        }
        Ok(())
    }
}

struct SplitKernel;

impl Kernel for SplitKernel {
    fn name(&self) -> &'static str {
        "test-split"
    }

    fn execute(
        &self,
        _context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        if outputs.len() != 2 {
            return Err(Error::Operator(
                "Split test kernel expects exactly two outputs".into(),
            ));
        }
        outputs[0].copy_from(&inputs[0])?;
        outputs[1].copy_from(&inputs[0])?;
        Ok(())
    }
}

fn infer_split(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    Ok(vec![inputs[0].clone(), inputs[0].clone()])
}

fn registry_with(kernel: Arc<dyn Kernel>, op: &str) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    registry.register(op, kernel).unwrap();
    registry
}

fn registry_relu_identity(relu: Arc<dyn Kernel>) -> KernelRegistry {
    let mut registry = KernelRegistry::new();
    registry.register("ReLU", relu).unwrap();
    registry
        .register("Identity", Arc::new(IdentityKernel))
        .unwrap();
    registry
}

fn validated(graph: &mut Graph) -> Vec<edge_graph::ValueId> {
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    graph.outputs().to_vec()
}

fn relu_graph(dims: &[usize]) -> Graph {
    let mut graph = Graph::new("relu_graph");
    let x = graph
        .add_input("x", DType::F32, Shape::new(dims).unwrap())
        .unwrap();
    let y = graph
        .add_node_single("ReLU", "relu", &[x], "y", Attributes::new())
        .unwrap();
    graph.mark_output(y).unwrap();
    graph
}

fn map_of(inputs: &[(&str, Tensor)]) -> BTreeMap<String, Tensor> {
    inputs
        .iter()
        .map(|(name, tensor)| ((*name).to_string(), tensor.clone()))
        .collect()
}

#[test]
fn injected_kernel_error_is_propagated_and_workspace_is_returned() {
    let mut graph = relu_graph(&[8]);
    let order = graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    assert_eq!(order.len(), 1);
    let backend = TestBackend::new(registry_with(Arc::new(ReluTestKernel::failing()), "ReLU"));
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let batch = Tensor::from_f32(
        Shape::new([8]).unwrap(),
        &[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -4.0, 5.0],
    )
    .unwrap();
    let inputs = map_of(&[("x", batch)]);

    let error = plan.run(&inputs).unwrap_err();
    match &error {
        Error::Execution { node, message } => {
            assert_eq!(node, "relu");
            assert!(message.contains("injected failure"));
        }
        other => panic!("expected execution error, got {other:?}"),
    }
    assert_eq!(plan.pool_stats().in_use_bytes, 0);

    let result = plan.run(&inputs).unwrap();
    assert_eq!(
        result.output("y").unwrap().as_f32().unwrap(),
        &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 5.0]
    );
    let stats = result.stats();
    assert_eq!(stats.nodes_executed, 1);
    assert_eq!(stats.workspace.in_use_bytes_at_end, 0);
    assert_eq!(stats.workspace.reservations, 0);
    assert!(stats.workspace.reuses >= 1);
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
}

#[test]
fn kernel_panic_is_contained_and_the_next_run_succeeds() {
    let mut graph = relu_graph(&[3]);
    let _ = validated(&mut graph);
    let backend = TestBackend::new(registry_with(Arc::new(ReluTestKernel::panicking()), "ReLU"));
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let inputs = map_of(&[(
        "x",
        Tensor::from_f32(Shape::new([3]).unwrap(), &[-1.0, 2.0, -3.0]).unwrap(),
    )]);
    let error = plan.run(&inputs).unwrap_err();
    match error {
        Error::Execution { node, message } => {
            assert_eq!(node, "relu");
            assert!(message.contains("kernel panicked"));
            assert!(message.contains("injected panic"));
        }
        other => panic!("expected execution error, got {other:?}"),
    }
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
    let result = plan.run(&inputs).unwrap();
    assert_eq!(
        result.output("y").unwrap().as_f32().unwrap(),
        &[0.0, 2.0, 0.0]
    );
}

#[test]
fn workspace_limit_failure_is_clean_and_does_not_leave_blocks_checked_out() {
    let mut graph = relu_graph(&[4096]);
    let _ = validated(&mut graph);
    let backend = TestBackend::new(registry_with(Arc::new(ReluTestKernel::new()), "ReLU"));
    let options = ExecutionOptions {
        workspace_limit_bytes: Some(1024),
        ..ExecutionOptions::default()
    };
    let mut plan = ExecutionPlan::compile(&graph, &backend, &options, 1024).unwrap();
    let values = vec![1.0f32; 4096];
    let inputs = map_of(&[(
        "x",
        Tensor::from_f32(Shape::new([4096]).unwrap(), &values).unwrap(),
    )]);
    let error = plan.run(&inputs).unwrap_err();
    assert!(matches!(error, Error::Execution { .. }));
    assert!(error.to_string().contains("allocation failed"));
    let stats = plan.pool_stats();
    assert_eq!(stats.in_use_bytes, 0);
    assert!(stats.reserved_bytes <= 1024);
    assert_eq!(stats.free_blocks, 0);

    assert!(matches!(
        plan.run(&BTreeMap::new()),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
    let second_error = plan.run(&inputs).unwrap_err();
    assert!(matches!(second_error, Error::Execution { .. }));
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
}

#[test]
fn profiling_switch_zero_node_plan_and_static_specs() {
    let mut graph = Graph::new("passthrough");
    let x = graph
        .add_input("x", DType::I64, Shape::new([2]).unwrap())
        .unwrap();
    graph.mark_output(x).unwrap();
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    let backend = TestBackend::new(KernelRegistry::new());
    let options = ExecutionOptions {
        profile: false,
        ..ExecutionOptions::default()
    };
    let mut plan = ExecutionPlan::compile(&graph, &backend, &options, 1024).unwrap();
    assert_eq!(plan.node_count(), 0);
    assert_eq!(plan.input_specs()[0].name, "x");
    assert_eq!(plan.output_specs()[0].shape, Shape::new([2]).unwrap());
    let inputs = map_of(&[(
        "x",
        Tensor::from_i64(Shape::new([2]).unwrap(), &[11, -22]).unwrap(),
    )]);
    let result = plan.run(&inputs).unwrap();
    assert_eq!(result.output("x").unwrap().as_i64().unwrap(), &[11, -22]);
    assert_eq!(result.stats().nodes_executed, 0);
    assert!(result.stats().node_timings.is_empty());
    assert_eq!(result.stats().total_op_elapsed_ns, 0);
    assert_eq!(result.stats().workspace.allocations, 0);
    assert!(!result.stats().profile_enabled);
    assert_eq!(result.stats().output_copies, 1);
}

#[test]
fn noncontiguous_inputs_are_converted_and_invalid_inputs_are_clear() {
    let mut graph = Graph::new("identity");
    let x = graph
        .add_input("x", DType::F32, Shape::new([2, 3]).unwrap())
        .unwrap();
    let y = graph
        .add_node_single("Identity", "identity", &[x], "y", Attributes::new())
        .unwrap();
    graph.mark_output(y).unwrap();
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    let backend = TestBackend::new(registry_with(Arc::new(IdentityKernel), "Identity"));
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let base =
        Tensor::from_f32(Shape::new([3, 2]).unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let noncontiguous = base.transpose(&[1, 0]).unwrap();
    assert!(!noncontiguous.is_contiguous());
    let mut input_map = BTreeMap::new();
    input_map.insert("x".to_string(), noncontiguous);
    let inputs = input_map;
    let result = plan.run(&inputs).unwrap();
    assert_eq!(
        result.output("y").unwrap().as_f32().unwrap(),
        &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    assert_eq!(result.stats().noncontiguous_inputs, 1);

    let valid = Tensor::zeros(Shape::new([2, 3]).unwrap(), DType::F32).unwrap();
    assert!(matches!(
        plan.run(&BTreeMap::new()),
        Err(Error::InvalidArgument(_))
    ));
    let extra = map_of(&[("x", valid.clone()), ("extra", valid.clone())]);
    let error = plan.run(&extra).unwrap_err();
    assert!(error.to_string().contains("unexpected input 'extra'"));
    let wrong_dtype = map_of(&[(
        "x",
        Tensor::zeros(Shape::new([2, 3]).unwrap(), DType::I32).unwrap(),
    )]);
    assert!(matches!(
        plan.run(&wrong_dtype),
        Err(Error::UnsupportedDataType(_))
    ));
    let wrong_shape = map_of(&[(
        "x",
        Tensor::zeros(Shape::new([3, 2]).unwrap(), DType::F32).unwrap(),
    )]);
    assert!(matches!(
        plan.run(&wrong_shape),
        Err(Error::InvalidShape(_))
    ));
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
    assert!(plan.run(&map_of(&[("x", valid)])).is_ok());
}

#[test]
fn later_runs_do_not_overwrite_previously_returned_outputs() {
    let mut graph = relu_graph(&[3]);
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    let backend = TestBackend::new(registry_with(Arc::new(ReluTestKernel::new()), "ReLU"));
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let first = plan
        .run(&map_of(&[(
            "x",
            Tensor::from_f32(Shape::new([3]).unwrap(), &[-1.0, 2.0, -3.0]).unwrap(),
        )]))
        .unwrap();
    let second = plan
        .run(&map_of(&[(
            "x",
            Tensor::from_f32(Shape::new([3]).unwrap(), &[4.0, 5.0, -6.0]).unwrap(),
        )]))
        .unwrap();
    assert_eq!(
        first.output("y").unwrap().as_f32().unwrap(),
        &[0.0, 2.0, 0.0]
    );
    assert_eq!(
        second.output("y").unwrap().as_f32().unwrap(),
        &[4.0, 5.0, 0.0]
    );
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
}

#[test]
fn compile_rejects_bad_options_missing_kernels_and_unvalidated_graphs() {
    let mut graph = relu_graph(&[2]);
    let backend = TestBackend::new(registry_with(Arc::new(ReluTestKernel::new()), "ReLU"));
    assert!(matches!(
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024),
        Err(Error::Graph(_))
    ));
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    let options = ExecutionOptions {
        threads: 0,
        ..ExecutionOptions::default()
    };
    let error = ExecutionPlan::compile(&graph, &backend, &options, 1024).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)));
    assert!(error.to_string().contains("outside the supported range"));
    let options = ExecutionOptions {
        threads: 257,
        ..ExecutionOptions::default()
    };
    assert!(matches!(
        ExecutionPlan::compile(&graph, &backend, &options, 1024),
        Err(Error::InvalidArgument(_))
    ));
    let options = ExecutionOptions {
        workspace_limit_bytes: Some(0),
        ..ExecutionOptions::default()
    };
    assert!(matches!(
        ExecutionPlan::compile(&graph, &backend, &options, 1024),
        Err(Error::InvalidArgument(_))
    ));
    let no_kernels = TestBackend::new(KernelRegistry::new());
    let error = ExecutionPlan::compile(&graph, &no_kernels, &ExecutionOptions::default(), 1024)
        .unwrap_err();
    assert!(matches!(error, Error::Operator(_)));
    assert!(error
        .to_string()
        .contains("provides no kernel for operator 'ReLU'"));
}

#[test]
fn plan_records_nodes_in_deterministic_execution_order() {
    let mut graph = Graph::new("chain");
    let x = graph
        .add_input("x", DType::F32, Shape::new([2]).unwrap())
        .unwrap();
    let a = graph
        .add_node_single("ReLU", "first_relu", &[x], "a", Attributes::new())
        .unwrap();
    let b = graph
        .add_node_single("Identity", "middle_identity", &[a], "b", Attributes::new())
        .unwrap();
    let c = graph
        .add_node_single("ReLU", "last_relu", &[b], "c", Attributes::new())
        .unwrap();
    graph.mark_output(c).unwrap();
    graph.validate(&OperatorRegistry::with_builtins()).unwrap();
    let backend = TestBackend::new(registry_relu_identity(Arc::new(ReluTestKernel::new())));
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let result = plan
        .run(&map_of(&[(
            "x",
            Tensor::from_f32(Shape::new([2]).unwrap(), &[-2.0, 3.0]).unwrap(),
        )]))
        .unwrap();
    assert_eq!(result.output("c").unwrap().as_f32().unwrap(), &[0.0, 3.0]);
    let timing = &result.stats().node_timings;
    assert_eq!(timing.len(), 3);
    assert_eq!(
        timing
            .iter()
            .map(|item| item.node_name.as_str())
            .collect::<Vec<_>>(),
        ["first_relu", "middle_identity", "last_relu"]
    );
    assert_eq!(
        timing.iter().map(|item| item.node_id).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(result.stats().nodes_executed, 3);
    assert_eq!(
        result.stats().total_op_elapsed_ns,
        timing.iter().map(|item| item.elapsed_ns).sum::<u64>()
    );
}

#[test]
fn multi_output_nodes_allocate_and_plan_all_output_ports() {
    let mut operators = OperatorRegistry::with_builtins();
    let split_definition = OperatorDefinition::new("Split", 1, 2, &[], infer_split);
    operators.register(split_definition).unwrap();
    let mut graph = Graph::new("split");
    let x = graph
        .add_input("x", DType::F32, Shape::new([2]).unwrap())
        .unwrap();
    let ports = graph
        .add_node(
            "Split",
            "split",
            &[x],
            &["left", "right"],
            Attributes::new(),
        )
        .unwrap();
    let copied = graph
        .add_node_single(
            "Identity",
            "copy_left",
            &[ports[0]],
            "copied",
            Attributes::new(),
        )
        .unwrap();
    graph.mark_output(ports[1]).unwrap();
    graph.mark_output(copied).unwrap();
    graph.validate(&operators).unwrap();

    let mut kernels = KernelRegistry::new();
    kernels.register("Split", Arc::new(SplitKernel)).unwrap();
    kernels
        .register("Identity", Arc::new(IdentityKernel))
        .unwrap();
    let backend = TestBackend::new(kernels);
    let mut plan =
        ExecutionPlan::compile(&graph, &backend, &ExecutionOptions::default(), 1024 * 1024)
            .unwrap();
    let result = plan
        .run(&map_of(&[(
            "x",
            Tensor::from_f32(Shape::new([2]).unwrap(), &[7.0, 8.0]).unwrap(),
        )]))
        .unwrap();
    assert_eq!(
        result.output("right").unwrap().as_f32().unwrap(),
        &[7.0, 8.0]
    );
    assert_eq!(
        result.output("copied").unwrap().as_f32().unwrap(),
        &[7.0, 8.0]
    );
    assert_eq!(result.outputs().len(), 2);
    assert_eq!(result.stats().nodes_executed, 2);
    assert_eq!(result.stats().output_copies, 2);
    assert_eq!(result.stats().workspace.in_use_bytes_at_end, 0);
    assert_eq!(plan.pool_stats().in_use_bytes, 0);
}
