// SPDX-License-Identifier: Apache-2.0
use crate::{ExecutionOptions, ExecutionResult, Model, Result, Runtime, Tensor};
use edge_backend_cpu::SimdMode;
use edge_core::{MemoryBudget, PoolStats};
use edge_engine::{ExecutionPlan, TensorSpec};
use std::collections::BTreeMap;

/// A reusable compiled execution plan and its private workspace pool.
pub struct Session {
    runtime: Runtime,
    model: Model,
    plan: ExecutionPlan,
    simd_mode: SimdMode,
    simd_active: bool,
}

/// P2 accounting for one inference, split by resource category.
///
/// `observed_peak_with_worker_stacks_bytes` adds only the estimated worker stack
/// reservations (typically 2 MiB/worker) to model constants, inputs, workspace
/// peak and outputs. It excludes caller-thread stack, allocator metadata, code,
/// C ABI/Python harness memory and process RSS; it is not a process peak-RSS
/// measurement. Workspace bytes are enforced by the session pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryReport {
    /// Logical bytes of folded model constants/weights.
    pub model_constant_bytes: usize,
    /// Logical bytes of supplied inputs (before any temporary contiguous copies).
    pub input_bytes: usize,
    /// Logical bytes of caller-owned outputs.
    pub output_bytes: usize,
    /// Workspace pool high-water checked-out bytes since session compile.
    pub workspace_peak_in_use_bytes: usize,
    /// Bytes currently owned by the workspace pool.
    pub workspace_reserved_bytes: usize,
    /// Configured hard limit for the workspace pool.
    pub workspace_configured_limit_bytes: usize,
    /// Worker threads requested by the execution plan.
    pub worker_threads: usize,
    /// Estimated worker stack reservation (2 MiB per worker, zero for threads<=1).
    pub estimated_worker_stack_bytes: usize,
    /// Sum of the categories above including estimated worker stacks.
    pub observed_peak_with_worker_stacks_bytes: usize,
    /// Accounting caveat.
    pub note: &'static str,
}

impl Session {
    pub(crate) fn new(
        runtime: Runtime,
        model: Model,
        options: ExecutionOptions,
        simd_mode: SimdMode,
    ) -> Result<Self> {
        let plan = runtime.compile_plan(&model, &options, simd_mode)?;
        let simd_active = edge_backend_cpu::CpuBackend::with_simd_mode(simd_mode)?.simd_active();
        Ok(Self {
            runtime,
            model,
            plan,
            simd_mode,
            simd_active,
        })
    }

    /// The model this session was compiled from.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The borrowed runtime (configuration/backend remain alive with the session).
    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Static inputs accepted by this session, in graph declaration order.
    pub fn input_specs(&self) -> &[TensorSpec] {
        self.plan.input_specs()
    }

    /// Static outputs produced by this session, in graph declaration order.
    pub fn output_specs(&self) -> &[TensorSpec] {
        self.plan.output_specs()
    }

    /// Backend family used by the compiled plan.
    pub fn backend_name(&self) -> &'static str {
        self.plan.backend_name()
    }

    /// Logical device used by the compiled plan.
    pub fn device(&self) -> &'static str {
        self.plan.device()
    }

    /// Number of executable nodes in the plan.
    pub fn node_count(&self) -> usize {
        self.plan.node_count()
    }

    /// SIMD selection captured when this session was compiled.
    pub fn simd_mode(&self) -> SimdMode {
        self.simd_mode
    }

    /// P3: whether the architecture-specific SIMD path was actually selected
    /// for this session (runtime feature detection + mode).
    pub fn simd_active(&self) -> bool {
        self.simd_active
    }

    /// Workspace pool accounting, including buffers cached from earlier runs.
    pub fn pool_stats(&self) -> PoolStats {
        self.plan.pool_stats()
    }

    /// Default workspace limit recorded in the runtime configuration.
    pub fn configured_workspace_limit(&self) -> usize {
        self.plan
            .options()
            .resolved_workspace_limit(self.runtime.config().default_workspace_bytes)
    }

    /// P2: split memory accounting for a completed inference into model weights,
    /// inputs, outputs, workspace, and estimated worker stacks.
    pub fn memory_report(
        &self,
        inputs: &BTreeMap<String, Tensor>,
        result: &ExecutionResult,
    ) -> MemoryReport {
        let input_bytes = inputs.values().map(|tensor| tensor.byte_len()).sum();
        self.memory_report_for_input_bytes(input_bytes, result)
    }

    /// P3: memory report when only the total input byte count is known (for
    /// example Arc-shared C ABI pending inputs).
    pub fn memory_report_for_input_bytes(
        &self,
        input_bytes: usize,
        result: &ExecutionResult,
    ) -> MemoryReport {
        let output_bytes = result
            .outputs()
            .values()
            .map(|tensor| tensor.byte_len())
            .sum();
        let workspace = &result.stats().workspace;
        let worker_threads = result.stats().worker_threads;
        let estimated_worker_stack_bytes =
            MemoryBudget::estimated_worker_stack_bytes(worker_threads);
        let model_constant_bytes = self.model.info().constant_bytes;
        let observed_peak_with_worker_stacks_bytes = model_constant_bytes
            .saturating_add(input_bytes)
            .saturating_add(workspace.peak_in_use_bytes)
            .saturating_add(output_bytes)
            .saturating_add(estimated_worker_stack_bytes);
        MemoryReport {
            model_constant_bytes,
            input_bytes,
            output_bytes,
            workspace_peak_in_use_bytes: workspace.peak_in_use_bytes,
            workspace_reserved_bytes: workspace.reserved_bytes,
            workspace_configured_limit_bytes: workspace.limit_bytes,
            worker_threads,
            estimated_worker_stack_bytes,
            observed_peak_with_worker_stacks_bytes,
            note: "runtime categories only; excludes caller stack, allocator metadata, code, harness and OS RSS",
        }
    }

    /// Execute with owned `(name, tensor)` pairs.
    ///
    /// Use [`Session::run_named`] when inputs are already in a map to avoid
    /// building a temporary map. Input tensors are not modified or retained after
    /// the call returns.
    pub fn run(&mut self, inputs: Vec<(String, Tensor)>) -> Result<ExecutionResult> {
        let mut named = BTreeMap::new();
        for (name, tensor) in inputs {
            if named.insert(name.clone(), tensor).is_some() {
                return Err(edge_core::Error::InvalidArgument(format!(
                    "input '{name}' was supplied more than once"
                )));
            }
        }
        self.run_named(&named)
    }

    /// Execute with a map of named tensors. The map is borrowed and not modified.
    pub fn run_named(&mut self, inputs: &BTreeMap<String, Tensor>) -> Result<ExecutionResult> {
        self.plan.run(inputs)
    }

    /// P3: execute with Arc-shared inputs. Contiguous inputs are not deep-copied
    /// on every inference; the caller's `Arc<Tensor>` stays immutable and is
    /// cloned only as a cheap reference-count increment.
    pub fn run_named_shared(
        &mut self,
        inputs: &BTreeMap<String, std::sync::Arc<Tensor>>,
    ) -> Result<ExecutionResult> {
        self.plan.run_shared(inputs)
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("model", &self.model.info().name)
            .field("nodes", &self.plan.node_count())
            .field("backend", &self.plan.backend_name())
            .finish()
    }
}
