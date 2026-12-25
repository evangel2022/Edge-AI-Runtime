// SPDX-License-Identifier: Apache-2.0
use crate::backend::Backend;
use edge_core::{Error, Result, Tensor};
use edge_ops::Attributes;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// Per-node metadata supplied to a kernel. The engine owns tensor allocation and
/// lifetime; kernels only compute into the provided output buffers.
pub struct KernelContext<'a> {
    /// Unique node name from the graph.
    pub node_name: &'a str,
    /// Canonical operator name.
    pub op_type: &'a str,
    /// Attributes already validated against the operator definition.
    pub attributes: &'a Attributes,
}

/// Backend-provided implementation of one operator.
pub trait Kernel: Send + Sync {
    /// A short implementation name for diagnostics, for example `cpu-sequential`.
    fn name(&self) -> &'static str;

    /// Execute against contiguous input tensors and pre-allocated output buffers.
    ///
    /// The engine wraps returned errors with the node name and catches panics.
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()>;
}

/// Map from canonical operator names to backend kernels.
#[derive(Clone, Default)]
pub struct KernelRegistry {
    kernels: BTreeMap<String, Arc<dyn Kernel>>,
}

impl KernelRegistry {
    /// Empty kernel registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a kernel; duplicate names are rejected.
    pub fn register(&mut self, operator: &str, kernel: Arc<dyn Kernel>) -> Result<()> {
        if operator.is_empty() {
            return Err(Error::Operator(
                "kernel registration requires a non-empty operator name".into(),
            ));
        }
        if self.kernels.contains_key(operator) {
            return Err(Error::Operator(format!(
                "a kernel for operator '{operator}' is already registered"
            )));
        }
        self.kernels.insert(operator.to_string(), kernel);
        Ok(())
    }

    /// Look up a kernel for an operator.
    pub fn get(&self, operator: &str) -> Option<&Arc<dyn Kernel>> {
        self.kernels.get(operator)
    }

    /// Registered operator names in deterministic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.kernels.keys().map(String::as_str)
    }

    /// Number of registered kernels.
    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    /// True when no kernels are registered.
    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// Build a backend view borrowed from this registry.
    pub fn as_backend(&self) -> RegistryBackend<'_> {
        RegistryBackend { kernels: self }
    }
}

impl fmt::Debug for KernelRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.kernels.keys()).finish()
    }
}

/// Borrowed backend adapter around a kernel registry, useful for tests and tools.
pub struct RegistryBackend<'a> {
    kernels: &'a KernelRegistry,
}

impl Backend for RegistryBackend<'_> {
    fn name(&self) -> &'static str {
        "custom-registry"
    }

    fn device(&self) -> &'static str {
        "unspecified"
    }

    fn kernels(&self) -> &KernelRegistry {
        self.kernels
    }
}
