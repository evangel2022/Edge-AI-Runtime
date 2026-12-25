// SPDX-License-Identifier: Apache-2.0
use crate::Session;
use edge_backend_cpu::{CpuBackend, SimdMode};
use edge_core::{Error, MemoryBudget, Result, RuntimeConfig, Tensor};
use edge_engine::{Backend, ExecutionOptions, ExecutionPlan, TensorSpec};
use edge_graph::{Graph, ValueKind};
use edge_onnx::{import_onnx_bytes, import_onnx_file, OnnxLimits, OnnxModel};
use edge_ops::OperatorRegistry;
use std::path::Path;
use std::sync::Arc;

pub(crate) struct RuntimeInner {
    config: RuntimeConfig,
    operators: OperatorRegistry,
}

/// Owns runtime configuration, operator definitions and the active backend.
///
/// Cloning a `Runtime` is cheap and shares the immutable configuration. Sessions
/// created from the same runtime still own independent execution plans and pools.
#[derive(Clone)]
pub struct Runtime {
    inner: Arc<RuntimeInner>,
}

impl Runtime {
    /// Validate configuration and register the built-in operators. The CPU
    /// backend is instantiated per session so SIMD selection can be chosen
    /// without changing this P0-compatible constructor.
    pub fn new(config: RuntimeConfig) -> Result<Self> {
        config.validate()?;
        let operators = OperatorRegistry::with_builtins();
        let backend = CpuBackend::new()?;
        for name in operators.names() {
            if backend.kernels().get(name).is_none() {
                return Err(Error::Internal(format!(
                    "CPU backend is missing a kernel for registered operator '{name}'"
                )));
            }
        }
        Ok(Self {
            inner: Arc::new(RuntimeInner { config, operators }),
        })
    }

    /// Construct a runtime with the default resource limits.
    pub fn with_defaults() -> Result<Self> {
        Self::new(RuntimeConfig::default())
    }

    /// P2: construct a runtime from an explicit memory/configuration budget.
    pub fn with_memory_budget(budget: MemoryBudget) -> Result<Self> {
        budget.validate()?;
        Self::new(budget.to_runtime_config())
    }

    /// P2: view the active configuration as a memory budget.
    pub fn memory_budget(&self) -> MemoryBudget {
        MemoryBudget::from_runtime_config(&self.inner.config)
    }

    /// Runtime version.
    pub fn version(&self) -> &'static str {
        crate::VERSION
    }

    /// Resource limits in effect for this runtime.
    pub fn config(&self) -> &RuntimeConfig {
        &self.inner.config
    }

    /// Backend family name (`cpu` in P0).
    pub fn backend_name(&self) -> &'static str {
        "cpu"
    }

    /// Stable logical device description (`cpu-sequential`), retained for P0
    /// API compatibility; P1 SIMD/threading are selected per session.
    pub fn device(&self) -> &'static str {
        "cpu-sequential"
    }

    /// Registered operator names in deterministic order.
    pub fn operator_names(&self) -> Vec<&str> {
        self.inner.operators.names().collect()
    }

    /// Load and validate a supported ONNX model from disk.
    pub fn load_onnx_file(&self, path: impl AsRef<Path>) -> Result<Model> {
        let limits = OnnxLimits::from(&self.inner.config);
        let imported = import_onnx_file(path, &limits)?;
        self.wrap_onnx(imported)
    }

    /// Load and validate a supported ONNX model from memory.
    pub fn load_onnx_bytes(&self, bytes: &[u8]) -> Result<Model> {
        let limits = OnnxLimits::from(&self.inner.config);
        let imported = import_onnx_bytes(bytes, &limits)?;
        self.wrap_onnx(imported)
    }

    /// Alias for [`Runtime::load_onnx_file`] for callers that prefer shorter names.
    pub fn load_onnx(&self, path: impl AsRef<Path>) -> Result<Model> {
        self.load_onnx_file(path)
    }

    /// Validate and wrap a programmatically built graph as a model.
    pub fn model_from_graph(&self, mut graph: Graph) -> Result<Model> {
        if graph.nodes().len() > self.inner.config.max_nodes {
            return Err(Error::Graph(format!(
                "graph has {} nodes, exceeding max_nodes {}",
                graph.nodes().len(),
                self.inner.config.max_nodes
            )));
        }
        if graph.values().len() > self.inner.config.max_values {
            return Err(Error::Graph(format!(
                "graph has {} values, exceeding max_values {}",
                graph.values().len(),
                self.inner.config.max_values
            )));
        }
        for value in graph.values() {
            if let ValueKind::Constant(tensor) = value.kind() {
                if tensor.byte_len() > self.inner.config.max_tensor_bytes {
                    return Err(Error::Graph(format!(
                        "constant '{}' is {} bytes, exceeding max_tensor_bytes {}",
                        value.name(),
                        tensor.byte_len(),
                        self.inner.config.max_tensor_bytes
                    )));
                }
            }
        }
        graph.validate(&self.inner.operators)?;
        Model::from_parts(graph, None)
    }

    /// Compile an execution plan and return a reusable session for `model`.
    pub fn create_session(&self, model: &Model, options: ExecutionOptions) -> Result<Session> {
        Session::new(self.clone(), model.clone(), options, SimdMode::Auto)
    }

    /// Compile a session with an explicit SIMD selection. `Auto` uses AVX2+FMA
    /// only when runtime CPU detection succeeds; `Scalar` uses optimized scalar
    /// loops with the generic scalar fallback kernels.
    pub fn create_session_with_simd(
        &self,
        model: &Model,
        options: ExecutionOptions,
        simd_mode: SimdMode,
    ) -> Result<Session> {
        Session::new(self.clone(), model.clone(), options, simd_mode)
    }

    /// Create a session with default options (single thread, profiling enabled,
    /// workspace limit from this runtime's configuration).
    pub fn create_session_default(&self, model: &Model) -> Result<Session> {
        self.create_session(model, ExecutionOptions::default())
    }

    fn wrap_onnx(&self, imported: OnnxModel) -> Result<Model> {
        let metadata = OnnxMetadata {
            ir_version: imported.ir_version(),
            opset_version: imported.opset_version(),
            producer_name: imported.producer_name().to_string(),
            producer_version: imported.producer_version().to_string(),
            model_version: imported.model_version(),
        };
        Model::from_parts(imported.into_graph(), Some(metadata))
    }

    pub(crate) fn compile_plan(
        &self,
        model: &Model,
        options: &ExecutionOptions,
        simd_mode: SimdMode,
    ) -> Result<ExecutionPlan> {
        let backend = CpuBackend::with_simd_mode(simd_mode)?;
        ExecutionPlan::compile(
            model.graph(),
            &backend,
            options,
            self.inner.config.default_workspace_bytes,
        )
    }
}

/// Version metadata captured from an imported ONNX model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxMetadata {
    /// ONNX IR version.
    pub ir_version: i64,
    /// Default-domain ONNX opset version.
    pub opset_version: i64,
    /// ONNX producer name.
    pub producer_name: String,
    /// ONNX producer version.
    pub producer_version: String,
    /// User model version field.
    pub model_version: i64,
}

/// Inspectable model metadata returned by [`Model::info`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Graph name.
    pub name: String,
    /// `onnx` or `native-graph`.
    pub format: &'static str,
    /// ONNX version metadata, when imported from ONNX.
    pub onnx: Option<OnnxMetadata>,
    /// Runtime inputs in declaration order.
    pub inputs: Vec<TensorSpec>,
    /// Outputs in declaration order.
    pub outputs: Vec<TensorSpec>,
    /// Number of executable graph nodes (Constant nodes are folded to values).
    pub node_count: usize,
    /// Number of values, including constants and placeholders.
    pub value_count: usize,
    /// Total logical byte size of constant tensors.
    pub constant_bytes: usize,
}

/// Immutable validated graph plus optional ONNX source metadata.
#[derive(Clone)]
pub struct Model {
    graph: Arc<Graph>,
    onnx: Option<OnnxMetadata>,
    info: ModelInfo,
}

impl Model {
    pub(crate) fn from_parts(graph: Graph, onnx: Option<OnnxMetadata>) -> Result<Self> {
        let mut inputs = Vec::with_capacity(graph.inputs().len());
        for &id in graph.inputs() {
            let value = graph.value(id)?;
            inputs.push(TensorSpec {
                name: value.name().to_string(),
                dtype: value.dtype().ok_or_else(|| {
                    Error::Graph(format!("validated input '{}' has no dtype", value.name()))
                })?,
                shape: value.shape().cloned().ok_or_else(|| {
                    Error::Graph(format!("validated input '{}' has no shape", value.name()))
                })?,
            });
        }
        let mut outputs = Vec::with_capacity(graph.outputs().len());
        for &id in graph.outputs() {
            let value = graph.value(id)?;
            outputs.push(TensorSpec {
                name: value.name().to_string(),
                dtype: value.dtype().ok_or_else(|| {
                    Error::Graph(format!("validated output '{}' has no dtype", value.name()))
                })?,
                shape: value.shape().cloned().ok_or_else(|| {
                    Error::Graph(format!("validated output '{}' has no shape", value.name()))
                })?,
            });
        }
        let constant_bytes = graph
            .values()
            .iter()
            .filter_map(|value| value.constant().map(Tensor::byte_len))
            .sum();
        let info = ModelInfo {
            name: graph.name().to_string(),
            format: if onnx.is_some() {
                "onnx"
            } else {
                "native-graph"
            },
            onnx: onnx.clone(),
            inputs,
            outputs,
            node_count: graph.nodes().len(),
            value_count: graph.values().len(),
            constant_bytes,
        };
        Ok(Self {
            graph: Arc::new(graph),
            onnx,
            info,
        })
    }

    /// Validated immutable graph.
    pub fn graph(&self) -> &Graph {
        self.graph.as_ref()
    }

    /// Model metadata for inspection and reporting.
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// ONNX version metadata, if this model was imported from ONNX.
    pub fn onnx_metadata(&self) -> Option<&OnnxMetadata> {
        self.onnx.as_ref()
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("name", &self.info.name)
            .field("format", &self.info.format)
            .field("node_count", &self.info.node_count)
            .field("value_count", &self.info.value_count)
            .finish()
    }
}
