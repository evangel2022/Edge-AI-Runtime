// SPDX-License-Identifier: Apache-2.0
//! Execution plans, backend/kernel abstractions, workspace lifetime management
//! and execution statistics.

#![forbid(unsafe_op_in_unsafe_fn)]

mod backend;
mod kernel;
mod options;
mod plan;
mod result;
mod thread_pool;

pub use backend::Backend;
pub use kernel::{Kernel, KernelContext, KernelRegistry};
pub use options::{ExecutionOptions, DEFAULT_WORKSPACE_BYTES};
pub use plan::ExecutionPlan;
pub use result::{
    ExecutionResult, ExecutionStats, NodeTiming, TensorSpec, TensorSummary, WorkspaceStats,
};
pub use thread_pool::{
    enter_thread_pool, parallel_map, parallel_worker_count, ActivePoolGuard, ParallelJobTrace,
    ParallelOutcome, ParallelTaskSpan, ParallelTrace, ThreadPool, PARALLEL_MIN_WORK,
};
