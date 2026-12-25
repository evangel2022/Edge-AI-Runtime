// SPDX-License-Identifier: Apache-2.0
use crate::thread_pool::ParallelJobTrace;
use edge_core::{DType, Shape, Tensor};
use std::collections::BTreeMap;

/// Static description of a runtime input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Value name.
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Static shape.
    pub shape: Shape,
}

/// Compact tensor description included in a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSummary {
    /// Value name.
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Logical shape.
    pub shape: Shape,
    /// Logical byte length.
    pub bytes: usize,
}

impl TensorSummary {
    pub(crate) fn new(name: &str, tensor: &Tensor) -> Self {
        Self {
            name: name.to_string(),
            dtype: tensor.dtype(),
            shape: tensor.shape().clone(),
            bytes: tensor.byte_len(),
        }
    }
}

/// Timing and shapes for one executed node. Present only when profiling is on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeTiming {
    /// Graph node index.
    pub node_id: usize,
    /// Graph node name.
    pub node_name: String,
    /// Operator name.
    pub op_type: String,
    /// Wall time spent inside the kernel only, in nanoseconds.
    pub elapsed_ns: u64,
    /// Inputs supplied to the kernel.
    pub inputs: Vec<TensorSummary>,
    /// Outputs produced by the kernel.
    pub outputs: Vec<TensorSummary>,
}

/// Workspace accounting for one invocation.
///
/// `allocations`, `reservations` and `reuses` are deltas for this run. The peak
/// is the pool's high-water mark since plan compilation and therefore covers
/// all runs using that session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceStats {
    /// Allocation requests served during this run.
    pub allocations: u64,
    /// New system buffers reserved during this run.
    pub reservations: u64,
    /// Requests served from the free list during this run.
    pub reuses: u64,
    /// High-water checked-out workspace bytes since plan compilation.
    pub peak_in_use_bytes: usize,
    /// Checked-out bytes after the run; zero when every buffer was released.
    pub in_use_bytes_at_end: usize,
    /// Bytes currently owned by the session pool after the run.
    pub reserved_bytes: usize,
    /// Configured pool limit.
    pub limit_bytes: usize,
}

/// Execution statistics returned with each inference result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionStats {
    /// Total wall time for validation, execution, output copying and cleanup.
    pub total_elapsed_ns: u64,
    /// Sum of kernel-only wall times; zero when profiling is disabled.
    pub total_op_elapsed_ns: u64,
    /// Number of graph nodes executed.
    pub nodes_executed: usize,
    /// Per-node profile entries in execution order.
    pub node_timings: Vec<NodeTiming>,
    /// Workspace allocation/lifetime statistics.
    pub workspace: WorkspaceStats,
    /// Inputs that required a non-contiguous-to-contiguous copy.
    pub noncontiguous_inputs: usize,
    /// Outputs copied into independent caller-owned storage.
    pub output_copies: usize,
    /// Whether per-node profiling was requested.
    pub profile_enabled: bool,
    /// Effective worker count requested for this execution plan.
    pub threads: usize,
    /// Configured worker threads for this execution plan.
    pub worker_threads: usize,
    /// Number of nodes that actually dispatched at least one parallel call.
    pub parallel_jobs: usize,
    /// Worker spans for nodes that used the pool. Empty for inline execution.
    pub parallel_traces: Vec<ParallelJobTrace>,
}

/// Outputs and statistics from one plan invocation.
#[derive(Debug, Clone)]
pub struct ExecutionResult {
    outputs: BTreeMap<String, Tensor>,
    stats: ExecutionStats,
}

impl ExecutionResult {
    pub(crate) fn new(outputs: BTreeMap<String, Tensor>, stats: ExecutionStats) -> Self {
        Self { outputs, stats }
    }

    /// Borrow a named output tensor.
    pub fn output(&self, name: &str) -> Option<&Tensor> {
        self.outputs.get(name)
    }

    /// All outputs in deterministic name order.
    pub fn outputs(&self) -> &BTreeMap<String, Tensor> {
        &self.outputs
    }

    /// Consume the result, yielding its output tensors.
    pub fn into_outputs(self) -> BTreeMap<String, Tensor> {
        self.outputs
    }

    /// Statistics for this invocation.
    pub fn stats(&self) -> &ExecutionStats {
        &self.stats
    }
}
