// SPDX-License-Identifier: Apache-2.0
use crate::config::RuntimeConfig;
use crate::error::{Error, Result};

/// P2 memory/configuration budget for embedded-oriented sessions.
///
/// This is an explicit accounting/limit configuration, not a claim that the
/// runtime uses static or bare-metal allocation. Workspace memory is enforced by
/// `MemoryPool`; model/weight/tensor limits are enforced by the ONNX importer and
/// native model validation. Stacks and allocator metadata are reported
/// separately as estimates and are not included in the workspace byte limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Maximum serialized model bytes.
    pub max_model_bytes: usize,
    /// Maximum single tensor/initializer bytes.
    pub max_tensor_bytes: usize,
    /// Hard limit for the per-session execution workspace pool.
    pub workspace_limit_bytes: usize,
    /// Maximum graph node count.
    pub max_nodes: usize,
    /// Maximum graph value count.
    pub max_values: usize,
}

impl MemoryBudget {
    /// Conservative embedded profile (4 MiB model, 2 MiB workspace).
    pub fn embedded_small() -> Self {
        Self {
            max_model_bytes: 4 * 1024 * 1024,
            max_tensor_bytes: 4 * 1024 * 1024,
            workspace_limit_bytes: 2 * 1024 * 1024,
            max_nodes: 10_000,
            max_values: 25_000,
        }
    }

    /// Validate positive limits.
    pub fn validate(&self) -> Result<()> {
        if self.max_model_bytes == 0
            || self.max_tensor_bytes == 0
            || self.workspace_limit_bytes == 0
            || self.max_nodes == 0
            || self.max_values == 0
        {
            return Err(Error::InvalidArgument(
                "memory budget limits must all be greater than zero".into(),
            ));
        }
        Ok(())
    }

    /// Convert this budget into the existing P0/P1 runtime configuration.
    pub fn to_runtime_config(&self) -> RuntimeConfig {
        RuntimeConfig {
            max_model_bytes: self.max_model_bytes,
            max_tensor_bytes: self.max_tensor_bytes,
            default_workspace_bytes: self.workspace_limit_bytes,
            max_nodes: self.max_nodes,
            max_values: self.max_values,
        }
    }

    /// Estimate of worker-thread stacks outside the workspace budget. Rust's
    /// standard thread stack reservation is typically 2 MiB per worker; the
    /// caller thread and OS/allocator overhead are separate and not included.
    pub fn estimated_worker_stack_bytes(worker_threads: usize) -> usize {
        // Worker pools are only created when threads > 1; threads=1 has zero
        // worker stacks (the caller thread already exists).
        if worker_threads <= 1 {
            0
        } else {
            worker_threads.saturating_mul(2 * 1024 * 1024)
        }
    }
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::from_runtime_config(&RuntimeConfig::default())
    }
}

impl MemoryBudget {
    /// Derive a budget view from an existing runtime configuration.
    pub fn from_runtime_config(config: &RuntimeConfig) -> Self {
        Self {
            max_model_bytes: config.max_model_bytes,
            max_tensor_bytes: config.max_tensor_bytes,
            workspace_limit_bytes: config.default_workspace_bytes,
            max_nodes: config.max_nodes,
            max_values: config.max_values,
        }
    }
}
