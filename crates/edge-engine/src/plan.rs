// SPDX-License-Identifier: Apache-2.0
use crate::backend::Backend;
use crate::kernel::{Kernel, KernelContext};
use crate::options::ExecutionOptions;
use crate::result::{
    ExecutionResult, ExecutionStats, NodeTiming, TensorSpec, TensorSummary, WorkspaceStats,
};
use crate::thread_pool::{enter_thread_pool, ThreadPool};
use edge_core::{Error, MemoryPool, Result, Tensor};
use edge_graph::{Graph, NodeId, ValueId, ValueKind};
use edge_ops::Attributes;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
struct PlanOutput {
    value: ValueId,
    name: String,
    dtype: edge_core::DType,
    shape: edge_core::Shape,
}

#[derive(Debug, Clone, Copy)]
enum ValueSource {
    GraphInput(usize),
    Constant(ValueId),
    StepOutput { step: usize, port: usize },
}

struct PlanStep {
    node_id: NodeId,
    name: String,
    op_type: String,
    kernel: Arc<dyn Kernel>,
    attributes: Attributes,
    inputs: Vec<ValueSource>,
    input_names: Vec<String>,
    outputs: Vec<PlanOutput>,
}

/// A compiled, deterministic execution plan with a reusable workspace pool.
///
/// Compilation performs no tensor computation. Each `run` validates inputs,
/// creates intermediate tensors from the bounded pool, records the last use of
/// every intermediate, and returns them to the pool automatically.
pub struct ExecutionPlan {
    graph_name: String,
    backend_name: &'static str,
    device: &'static str,
    input_specs: Vec<TensorSpec>,
    input_values: Vec<ValueId>,
    output_specs: Vec<TensorSpec>,
    output_values: Vec<ValueId>,
    steps: Vec<PlanStep>,
    step_output_values: Vec<Vec<ValueId>>,
    constants: Vec<Option<Arc<Tensor>>>,
    releases: Vec<Vec<ValueId>>,
    pool: MemoryPool,
    thread_pool: Option<Arc<ThreadPool>>,
    options: ExecutionOptions,
}

impl fmt::Debug for ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutionPlan")
            .field("graph_name", &self.graph_name)
            .field("backend", &self.backend_name)
            .field("device", &self.device)
            .field("nodes", &self.steps.len())
            .field("inputs", &self.input_specs.len())
            .field("outputs", &self.output_specs.len())
            .field("workspace_limit_bytes", &self.pool.stats().limit_bytes)
            .finish()
    }
}

impl ExecutionPlan {
    /// Compile a plan from a validated graph and a backend implementing every
    /// operator used by the graph.
    pub fn compile(
        graph: &Graph,
        backend: &dyn Backend,
        options: &ExecutionOptions,
        default_workspace_bytes: usize,
    ) -> Result<Self> {
        options.validate()?;
        if !graph.is_resolved() {
            return Err(Error::Graph(
                "graph must be validated before execution-plan compilation".into(),
            ));
        }
        let topo = graph.topological_order()?;
        let workspace_limit = options.resolved_workspace_limit(default_workspace_bytes);
        let pool = MemoryPool::new(workspace_limit)?;
        let thread_pool = if options.threads > 1 {
            Some(Arc::new(ThreadPool::new(options.threads)?))
        } else {
            None
        };

        let mut input_specs = Vec::with_capacity(graph.inputs().len());
        let mut input_index_by_value = vec![None; graph.values().len()];
        for (index, &value_id) in graph.inputs().iter().enumerate() {
            let value = graph.value(value_id)?;
            input_index_by_value[value_id.0] = Some(index);
            input_specs.push(TensorSpec {
                name: value.name().to_string(),
                dtype: value.dtype().ok_or_else(|| {
                    Error::Graph(format!("input '{}' has no dtype", value.name()))
                })?,
                shape: value.shape().cloned().ok_or_else(|| {
                    Error::Graph(format!("input '{}' has no shape", value.name()))
                })?,
            });
        }

        let mut output_specs = Vec::with_capacity(graph.outputs().len());
        let mut output_values = Vec::with_capacity(graph.outputs().len());
        let mut graph_outputs = HashSet::new();
        for &value_id in graph.outputs() {
            let value = graph.value(value_id)?;
            graph_outputs.insert(value_id);
            output_values.push(value_id);
            output_specs.push(TensorSpec {
                name: value.name().to_string(),
                dtype: value.dtype().ok_or_else(|| {
                    Error::Graph(format!("output '{}' has no dtype", value.name()))
                })?,
                shape: value.shape().cloned().ok_or_else(|| {
                    Error::Graph(format!("output '{}' has no shape", value.name()))
                })?,
            });
        }

        let mut constants: Vec<Option<Arc<Tensor>>> = vec![None; graph.values().len()];
        for value in graph.values() {
            if let ValueKind::Constant(tensor) = value.kind() {
                let tensor = if tensor.is_contiguous() {
                    tensor.clone()
                } else {
                    tensor.to_contiguous()?
                };
                constants[value.id().0] = Some(Arc::new(tensor));
            }
        }

        let graph_kernels = backend.kernels();
        let mut producer_step: Vec<Option<(usize, usize)>> = vec![None; graph.values().len()];
        let mut steps: Vec<PlanStep> = Vec::with_capacity(topo.len());
        let mut step_output_values: Vec<Vec<ValueId>> = Vec::with_capacity(topo.len());
        let mut last_use: Vec<Option<usize>> = vec![None; graph.values().len()];

        for (step_index, &node_id) in topo.iter().enumerate() {
            let node = graph.node(node_id)?;
            let kernel = graph_kernels.get(node.op_type()).ok_or_else(|| {
                Error::Operator(format!(
                    "backend '{}' provides no kernel for operator '{}' (node '{}')",
                    backend.name(),
                    node.op_type(),
                    node.name()
                ))
            })?;
            let mut inputs = Vec::with_capacity(node.inputs().len());
            let mut input_names = Vec::with_capacity(node.inputs().len());
            for &value_id in node.inputs() {
                let value = graph.value(value_id)?;
                input_names.push(value.name().to_string());
                if let Some(index) = input_index_by_value[value_id.0] {
                    inputs.push(ValueSource::GraphInput(index));
                } else if constants[value_id.0].is_some() {
                    inputs.push(ValueSource::Constant(value_id));
                } else if let Some((producer, port)) = producer_step[value_id.0] {
                    inputs.push(ValueSource::StepOutput {
                        step: producer,
                        port,
                    });
                } else {
                    return Err(Error::Graph(format!(
                        "node '{}' reads '{}' before it is produced",
                        node.name(),
                        value.name()
                    )));
                }
                last_use[value_id.0] = Some(step_index);
            }
            let mut outputs = Vec::with_capacity(node.outputs().len());
            for (port, &value_id) in node.outputs().iter().enumerate() {
                let value = graph.value(value_id)?;
                outputs.push(PlanOutput {
                    value: value_id,
                    name: value.name().to_string(),
                    dtype: value.dtype().ok_or_else(|| {
                        Error::Graph(format!("value '{}' has no dtype", value.name()))
                    })?,
                    shape: value.shape().cloned().ok_or_else(|| {
                        Error::Graph(format!("value '{}' has no shape", value.name()))
                    })?,
                });
                producer_step[value_id.0] = Some((step_index, port));
            }
            let output_values: Vec<ValueId> = node.outputs().to_vec();
            steps.push(PlanStep {
                node_id,
                name: node.name().to_string(),
                op_type: node.op_type().to_string(),
                kernel: Arc::clone(kernel),
                attributes: node.attributes().clone(),
                inputs,
                input_names,
                outputs,
            });
            step_output_values.push(output_values);
        }

        // Release an intermediate immediately after its last consumer. Values
        // that are graph outputs are copied at the end and therefore stay alive
        // until the environment is dropped.
        let mut releases = vec![Vec::new(); steps.len()];
        for (step_index, step) in steps.iter().enumerate() {
            for output in &step.outputs {
                if graph_outputs.contains(&output.value) {
                    continue;
                }
                let release_at = last_use[output.value.0].unwrap_or(step_index);
                if release_at >= step_index && release_at < steps.len() {
                    releases[release_at].push(output.value);
                }
            }
        }

        Ok(Self {
            graph_name: graph.name().to_string(),
            backend_name: backend.name(),
            device: backend.device(),
            input_specs,
            input_values: graph.inputs().to_vec(),
            output_specs,
            output_values,
            steps,
            step_output_values,
            constants,
            releases,
            pool,
            thread_pool,
            options: options.clone(),
        })
    }

    /// Name of the source graph.
    pub fn graph_name(&self) -> &str {
        &self.graph_name
    }

    /// Backend family used to compile the plan.
    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Logical device description of the backend.
    pub fn device(&self) -> &'static str {
        self.device
    }

    /// Static runtime inputs in declaration order.
    pub fn input_specs(&self) -> &[TensorSpec] {
        &self.input_specs
    }

    /// Static graph outputs in declaration order.
    pub fn output_specs(&self) -> &[TensorSpec] {
        &self.output_specs
    }

    /// Number of executable nodes in the compiled plan.
    pub fn node_count(&self) -> usize {
        self.steps.len()
    }

    /// Execution options captured at compilation.
    pub fn options(&self) -> &ExecutionOptions {
        &self.options
    }

    /// Current workspace accounting, including buffers cached between runs.
    pub fn pool_stats(&self) -> edge_core::PoolStats {
        self.pool.stats()
    }

    /// Execute the graph with named inputs and return independent output copies.
    pub fn run(&mut self, inputs: &BTreeMap<String, Tensor>) -> Result<ExecutionResult> {
        // P0/P1-compatible owned-input API. The P3 shared-input entry point
        // below avoids deep-cloning contiguous inputs on every call.
        let mut shared: BTreeMap<String, Arc<Tensor>> = BTreeMap::new();
        let mut noncontiguous_hint = 0usize;
        for (name, tensor) in inputs {
            if tensor.is_contiguous() {
                shared.insert(name.clone(), Arc::new(tensor.clone()));
            } else {
                noncontiguous_hint += 1;
                shared.insert(name.clone(), Arc::new(tensor.to_contiguous()?));
            }
        }
        self.run_shared_internal(&shared, noncontiguous_hint)
    }

    /// P3: execute with Arc-shared input tensors. Contiguous inputs are borrowed
    /// via `Arc::clone` instead of deep-copied; non-contiguous inputs are still
    /// made contiguous (one copy) and reported in `noncontiguous_inputs`.
    pub fn run_shared(
        &mut self,
        inputs: &BTreeMap<String, Arc<Tensor>>,
    ) -> Result<ExecutionResult> {
        self.run_shared_internal(inputs, 0)
    }

    fn run_shared_internal(
        &mut self,
        inputs: &BTreeMap<String, Arc<Tensor>>,
        noncontiguous_hint: usize,
    ) -> Result<ExecutionResult> {
        let total_start = Instant::now();
        let pool_before = self.pool.stats();

        let mut supplied: HashMap<&str, &Arc<Tensor>> = HashMap::with_capacity(inputs.len());
        for (name, tensor) in inputs {
            if supplied.insert(name.as_str(), tensor).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "input '{name}' was supplied more than once"
                )));
            }
        }
        let expected_names: HashSet<&str> = self
            .input_specs
            .iter()
            .map(|spec| spec.name.as_str())
            .collect();
        for name in supplied.keys() {
            if !expected_names.contains(*name) {
                return Err(Error::InvalidArgument(format!(
                    "unexpected input '{name}' for graph '{}'",
                    self.graph_name
                )));
            }
        }
        let mut input_bindings: Vec<Arc<Tensor>> = Vec::with_capacity(self.input_specs.len());
        let mut noncontiguous_inputs = noncontiguous_hint;
        for spec in &self.input_specs {
            let tensor = supplied.get(spec.name.as_str()).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "missing input '{}' for graph '{}'",
                    spec.name, self.graph_name
                ))
            })?;
            if tensor.dtype() != spec.dtype {
                return Err(Error::UnsupportedDataType(format!(
                    "input '{}' expects {}, got {}",
                    spec.name,
                    spec.dtype,
                    tensor.dtype()
                )));
            }
            if tensor.shape() != &spec.shape {
                return Err(Error::InvalidShape(format!(
                    "input '{}' expects shape {}, got {}",
                    spec.name,
                    spec.shape,
                    tensor.shape()
                )));
            }
            if tensor.is_contiguous() {
                input_bindings.push(Arc::clone(tensor));
            } else {
                noncontiguous_inputs += 1;
                input_bindings.push(Arc::new(tensor.to_contiguous()?));
            }
        }

        let mut env: HashMap<ValueId, Arc<Tensor>> = HashMap::new();
        for (&value_id, binding) in self.input_values.iter().zip(&input_bindings) {
            env.insert(value_id, Arc::clone(binding));
        }

        let mut node_timings = Vec::new();
        let mut total_op_elapsed_ns = 0u64;
        let mut nodes_executed = 0usize;
        let profile = self.options.profile;
        let mut parallel_jobs = 0usize;
        let mut parallel_traces = Vec::new();

        for step_index in 0..self.steps.len() {
            let step = &self.steps[step_index];
            let mut kernel_inputs: Vec<Arc<Tensor>> = Vec::with_capacity(step.inputs.len());
            for source in &step.inputs {
                let tensor = match *source {
                    ValueSource::GraphInput(index) => Arc::clone(&input_bindings[index]),
                    ValueSource::Constant(id) => self.constants[id.0]
                        .as_ref()
                        .map(Arc::clone)
                        .ok_or_else(|| {
                            Error::Internal(format!("missing constant for value {}", id.0))
                        })?,
                    ValueSource::StepOutput { step, port } => {
                        let value_id = self.step_output_values[step][port];
                        env.get(&value_id).map(Arc::clone).ok_or_else(|| {
                            Error::Internal(format!(
                                "step {} output port {} was released before step {} consumed it",
                                step, port, step_index
                            ))
                        })?
                    }
                };
                kernel_inputs.push(tensor);
            }

            let mut outputs: Vec<Tensor> = Vec::with_capacity(step.outputs.len());
            for output in &step.outputs {
                let tensor = Tensor::zeros_in(&self.pool, output.shape.clone(), output.dtype)
                    .map_err(|error| Error::Execution {
                        node: step.name.clone(),
                        message: format!("output '{}' allocation failed: {error}", output.name),
                    })?;
                outputs.push(tensor);
            }

            let context = KernelContext {
                node_name: &step.name,
                op_type: &step.op_type,
                attributes: &step.attributes,
            };
            let kernel_start = Instant::now();
            let job_id = self
                .thread_pool
                .as_ref()
                .map(|pool| pool.begin_job(format!("{}:{}", step.name, step.op_type)));
            let active_pool_guard = enter_thread_pool(self.thread_pool.as_ref());
            let kernel_result = catch_unwind(AssertUnwindSafe(|| {
                step.kernel.execute(&context, &kernel_inputs, &mut outputs)
            }));
            drop(active_pool_guard);
            let elapsed_ns = if profile {
                kernel_start.elapsed().as_nanos().min(u64::MAX as u128) as u64
            } else {
                0
            };
            if let (Some(pool), Some(job_id)) = (&self.thread_pool, job_id) {
                if let Some(job_trace) = pool.end_job(job_id) {
                    if !job_trace.calls.is_empty() {
                        parallel_jobs += 1;
                        parallel_traces.push(job_trace);
                    }
                }
            }
            match kernel_result {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    return Err(Error::Execution {
                        node: step.name.clone(),
                        message: error.to_string(),
                    });
                }
                Err(payload) => {
                    return Err(Error::Execution {
                        node: step.name.clone(),
                        message: format!("kernel panicked: {}", panic_message(payload)),
                    });
                }
            }
            nodes_executed += 1;
            total_op_elapsed_ns = total_op_elapsed_ns.saturating_add(elapsed_ns);

            if profile {
                let input_summaries = kernel_inputs
                    .iter()
                    .zip(&step.input_names)
                    .map(|(tensor, name)| TensorSummary::new(name, tensor))
                    .collect();
                let output_summaries = outputs
                    .iter()
                    .zip(&step.outputs)
                    .map(|(tensor, output)| TensorSummary::new(&output.name, tensor))
                    .collect();
                node_timings.push(NodeTiming {
                    node_id: step.node_id.0,
                    node_name: step.name.clone(),
                    op_type: step.op_type.clone(),
                    elapsed_ns,
                    inputs: input_summaries,
                    outputs: output_summaries,
                });
            }

            for (output, tensor) in step.outputs.iter().zip(outputs) {
                env.insert(output.value, Arc::new(tensor));
            }
            for value_id in &self.releases[step_index] {
                env.remove(value_id);
            }
        }

        let mut outputs = BTreeMap::new();
        for (spec, &value_id) in self.output_specs.iter().zip(&self.output_values) {
            let tensor = if let Some(tensor) = env.get(&value_id) {
                tensor
            } else if let Some(tensor) = self
                .constants
                .get(value_id.0)
                .and_then(|constant| constant.as_ref())
            {
                tensor
            } else {
                return Err(Error::Internal(format!(
                    "graph output '{}' is unavailable after execution",
                    spec.name
                )));
            };
            // Tensor::clone performs a deep copy, so results stay valid when the
            // next run reuses every workspace buffer.
            outputs.insert(spec.name.clone(), tensor.as_ref().clone());
        }
        let output_copies = outputs.len();
        drop(env);
        drop(input_bindings);

        let pool_after = self.pool.stats();
        let workspace = WorkspaceStats {
            allocations: pool_after
                .allocations
                .saturating_sub(pool_before.allocations),
            reservations: pool_after
                .reservations
                .saturating_sub(pool_before.reservations),
            reuses: pool_after.reuses.saturating_sub(pool_before.reuses),
            peak_in_use_bytes: pool_after.peak_in_use_bytes,
            in_use_bytes_at_end: pool_after.in_use_bytes,
            reserved_bytes: pool_after.reserved_bytes,
            limit_bytes: pool_after.limit_bytes,
        };
        let stats = ExecutionStats {
            total_elapsed_ns: total_start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            total_op_elapsed_ns,
            nodes_executed,
            node_timings,
            workspace,
            noncontiguous_inputs,
            output_copies,
            profile_enabled: profile,
            threads: self.options.threads,
            worker_threads: self.options.threads,
            parallel_jobs,
            parallel_traces,
        };
        Ok(ExecutionResult::new(outputs, stats))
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
