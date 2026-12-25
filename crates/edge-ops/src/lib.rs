// SPDX-License-Identifier: Apache-2.0
//! Operator definitions, shape inference, attributes and the operator registry.
//!
//! This crate contains no CPU kernel implementations. Backends provide kernels
//! through `edge-engine`'s `KernelRegistry`.

#![forbid(unsafe_op_in_unsafe_fn)]

mod attributes;
mod builtins;
mod definition;
mod inference;
mod p1_ops;
mod registry;

pub use attributes::{AttributeKind, AttributeSpec, AttributeValue, Attributes};
pub use builtins::builtin_definitions;
pub use definition::{InferShapesFn, OperatorDefinition, TensorInfo};
pub use inference::{
    broadcast_shape, infer_add_mul, infer_identity, infer_matmul, infer_relu, infer_sigmoid,
    infer_softmax, matmul_shape, normalize_softmax_axis, softmax_axis,
};
pub use p1_ops::{
    concat_shape, flatten_shape, gemm_shape, global_average_pool_shape, reduce_mean_shape,
    reshape_shape, transpose_shape,
};
pub use registry::OperatorRegistry;
