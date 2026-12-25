// SPDX-License-Identifier: Apache-2.0
//! A small, self-contained reader for the supported ONNX subset.
//!
//! The parser reads ONNX protobuf wire data directly; it does not depend on the
//! ONNX Python package, ONNX Runtime, prost or any other inference engine.

#![forbid(unsafe_op_in_unsafe_fn)]

mod import;
mod proto;
mod tensor;
mod wire;

use edge_core::RuntimeConfig;
pub use import::{import_onnx_bytes, import_onnx_file, OnnxModel};

/// Lowest ONNX IR version accepted by the P0 reader.
pub const MIN_IR_VERSION: i64 = 4;
/// Highest ONNX IR version accepted by the P0 reader.
pub const MAX_IR_VERSION: i64 = 14;
/// Lowest default-domain ONNX opset with the semantics implemented by P0.
pub const MIN_OPSET_VERSION: i64 = 13;
/// Highest default-domain ONNX opset declared as supported by P0.
pub const MAX_OPSET_VERSION: i64 = 28;
/// ONNX operator names mapped by the importer. `Relu` is stored internally as
/// `ReLU`; `Constant` is folded at import time and is not a runtime operator.
pub const SUPPORTED_OPERATORS: [&str; 14] = [
    "Add",
    "Mul",
    "MatMul",
    "Relu",
    "Sigmoid",
    "Softmax",
    "Identity",
    "Reshape",
    "Transpose",
    "Flatten",
    "Concat",
    "Gemm",
    "ReduceMean",
    "GlobalAveragePool",
];

/// Parser resource limits, aligned with [`RuntimeConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxLimits {
    /// Maximum serialized model size.
    pub max_model_bytes: usize,
    /// Maximum logical or raw bytes for one tensor.
    pub max_tensor_bytes: usize,
    /// Maximum nodes in the graph.
    pub max_nodes: usize,
    /// Maximum values (inputs, constants, intermediates, outputs).
    pub max_values: usize,
}

impl Default for OnnxLimits {
    fn default() -> Self {
        Self::from(&RuntimeConfig::default())
    }
}

impl From<&RuntimeConfig> for OnnxLimits {
    fn from(config: &RuntimeConfig) -> Self {
        Self {
            max_model_bytes: config.max_model_bytes,
            max_tensor_bytes: config.max_tensor_bytes,
            max_nodes: config.max_nodes,
            max_values: config.max_values,
        }
    }
}
