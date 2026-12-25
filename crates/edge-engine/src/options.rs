// SPDX-License-Identifier: Apache-2.0
use edge_core::{Error, Result};

/// Default per-session workspace limit: 128 MiB.
pub const DEFAULT_WORKSPACE_BYTES: usize = 128 * 1024 * 1024;

/// Execution-time controls shared by every backend invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionOptions {
    /// Requested worker threads for the execution plan, in `1..=256`.
    /// `threads=1` never creates a pool; optimized kernels bypass scheduling for
    /// small work and otherwise use their runtime-selected implementation.
    pub threads: usize,
    /// Workspace byte limit. `None` uses the runtime configuration default.
    pub workspace_limit_bytes: Option<usize>,
    /// Collect per-node timing and tensor metadata in execution results.
    pub profile: bool,
}

impl Default for ExecutionOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            workspace_limit_bytes: None,
            profile: true,
        }
    }
}

impl ExecutionOptions {
    /// Reject options this release cannot honor.
    pub fn validate(&self) -> Result<()> {
        if self.threads == 0 || self.threads > 256 {
            return Err(Error::InvalidArgument(format!(
                "threads={} is outside the supported range 1..=256",
                self.threads
            )));
        }
        if self.workspace_limit_bytes == Some(0) {
            return Err(Error::InvalidArgument(
                "workspace_limit_bytes must be greater than zero".into(),
            ));
        }
        Ok(())
    }

    /// Resolve the effective workspace limit against a runtime default.
    pub fn resolved_workspace_limit(&self, runtime_default: usize) -> usize {
        self.workspace_limit_bytes.unwrap_or(runtime_default)
    }
}
