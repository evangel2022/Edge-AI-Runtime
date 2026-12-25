// SPDX-License-Identifier: Apache-2.0
use crate::error::{Error, Result};

/// Runtime resource limits. The same values apply to native and ONNX graphs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Maximum serialized model file size in bytes.
    pub max_model_bytes: usize,
    /// Maximum byte size of any single tensor, including initializers.
    pub max_tensor_bytes: usize,
    /// Default per-session workspace limit when options do not override it.
    pub default_workspace_bytes: usize,
    /// Maximum nodes accepted in one model graph.
    pub max_nodes: usize,
    /// Maximum values (inputs, constants, intermediates, outputs) in a graph.
    pub max_values: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_model_bytes: 64 * 1024 * 1024,
            max_tensor_bytes: 64 * 1024 * 1024,
            default_workspace_bytes: 128 * 1024 * 1024,
            max_nodes: 100_000,
            max_values: 250_000,
        }
    }
}

impl RuntimeConfig {
    /// Reject zero limits that would make the runtime unusable.
    pub fn validate(&self) -> Result<()> {
        if self.max_model_bytes == 0
            || self.max_tensor_bytes == 0
            || self.default_workspace_bytes == 0
            || self.max_nodes == 0
            || self.max_values == 0
        {
            return Err(Error::InvalidArgument(
                "runtime configuration limits must all be greater than zero".into(),
            ));
        }
        Ok(())
    }
}
