// SPDX-License-Identifier: Apache-2.0
//! Unified public API for Edge AI Runtime.
//!
//! A `Runtime` owns configuration, operator definitions and the CPU backend.
//! `Model` values are immutable compiled graph descriptions. `Session` owns an
//! `ExecutionPlan` with its own reusable workspace pool and can be run repeatedly.

#![forbid(unsafe_op_in_unsafe_fn)]

mod runtime;
mod session;
mod tensor_io;

pub use edge_backend_cpu::{detect_cpu_features, CpuFeatures, SimdMode};
pub use edge_core::{
    DType, Error, MemoryBudget, MemoryPool, PoolStats, Result, RuntimeConfig, Shape, Tensor,
};
pub use edge_engine::{
    ExecutionOptions, ExecutionResult, ExecutionStats, NodeTiming, ParallelJobTrace,
    ParallelTaskSpan, ParallelTrace, TensorSpec, TensorSummary, ThreadPool, WorkspaceStats,
};
pub use edge_graph::{Graph, NodeId, ValueId};
pub use edge_ops::{AttributeValue, Attributes};
pub use runtime::{Model, ModelInfo, OnnxMetadata, Runtime};
pub use session::{MemoryReport, Session};
pub use tensor_io::{decode_tensor, encode_tensor, read_tensor_file, write_tensor_file};

/// Runtime semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
