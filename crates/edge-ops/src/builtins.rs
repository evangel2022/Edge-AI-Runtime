// SPDX-License-Identifier: Apache-2.0
use crate::attributes::{AttributeKind, AttributeSpec};
use crate::definition::OperatorDefinition;
use crate::inference::{
    infer_add_mul, infer_identity, infer_matmul, infer_relu, infer_sigmoid, infer_softmax,
};
use crate::p1_ops::{
    concat_shape, flatten_shape, gemm_shape, global_average_pool_shape, reduce_mean_shape,
    reshape_shape, transpose_shape,
};

const ADD_MUL_ATTRIBUTES: &[AttributeSpec] = &[];
const UNARY_ATTRIBUTES: &[AttributeSpec] = &[];
const SOFTMAX_ATTRIBUTES: &[AttributeSpec] = &[AttributeSpec {
    name: "axis",
    kind: AttributeKind::Int,
    required: false,
}];
const RESHAPE_ATTRIBUTES: &[AttributeSpec] = &[AttributeSpec {
    name: "shape",
    kind: AttributeKind::Ints,
    required: true,
}];
const TRANSPOSE_ATTRIBUTES: &[AttributeSpec] = &[AttributeSpec {
    name: "perm",
    kind: AttributeKind::Ints,
    required: false,
}];
const FLATTEN_ATTRIBUTES: &[AttributeSpec] = &[AttributeSpec {
    name: "axis",
    kind: AttributeKind::Int,
    required: false,
}];
const CONCAT_ATTRIBUTES: &[AttributeSpec] = &[AttributeSpec {
    name: "axis",
    kind: AttributeKind::Int,
    required: true,
}];
const GEMM_ATTRIBUTES: &[AttributeSpec] = &[
    AttributeSpec {
        name: "alpha",
        kind: AttributeKind::Float,
        required: false,
    },
    AttributeSpec {
        name: "beta",
        kind: AttributeKind::Float,
        required: false,
    },
    AttributeSpec {
        name: "transA",
        kind: AttributeKind::Int,
        required: false,
    },
    AttributeSpec {
        name: "transB",
        kind: AttributeKind::Int,
        required: false,
    },
];
const REDUCE_MEAN_ATTRIBUTES: &[AttributeSpec] = &[
    AttributeSpec {
        name: "axes",
        kind: AttributeKind::Ints,
        required: false,
    },
    AttributeSpec {
        name: "keepdims",
        kind: AttributeKind::Int,
        required: false,
    },
];

/// The seven P0 operators plus seven P1 shape/layout/compute extensions.
/// Registration is data-only; kernels live in a backend crate.
pub fn builtin_definitions() -> Vec<OperatorDefinition> {
    vec![
        OperatorDefinition::new("Add", 2, 1, ADD_MUL_ATTRIBUTES, infer_add_mul),
        OperatorDefinition::new("Mul", 2, 1, ADD_MUL_ATTRIBUTES, infer_add_mul),
        OperatorDefinition::new("MatMul", 2, 1, ADD_MUL_ATTRIBUTES, infer_matmul),
        OperatorDefinition::new("ReLU", 1, 1, UNARY_ATTRIBUTES, infer_relu),
        OperatorDefinition::new("Sigmoid", 1, 1, UNARY_ATTRIBUTES, infer_sigmoid),
        OperatorDefinition::new("Softmax", 1, 1, SOFTMAX_ATTRIBUTES, infer_softmax),
        OperatorDefinition::new("Identity", 1, 1, UNARY_ATTRIBUTES, infer_identity),
        OperatorDefinition::new("Reshape", 1, 1, RESHAPE_ATTRIBUTES, reshape_shape),
        OperatorDefinition::new("Transpose", 1, 1, TRANSPOSE_ATTRIBUTES, transpose_shape),
        OperatorDefinition::new("Flatten", 1, 1, FLATTEN_ATTRIBUTES, flatten_shape),
        OperatorDefinition::new_variadic("Concat", 1, None, 1, CONCAT_ATTRIBUTES, concat_shape),
        OperatorDefinition::new_variadic("Gemm", 2, Some(3), 1, GEMM_ATTRIBUTES, gemm_shape),
        OperatorDefinition::new(
            "ReduceMean",
            1,
            1,
            REDUCE_MEAN_ATTRIBUTES,
            reduce_mean_shape,
        ),
        OperatorDefinition::new(
            "GlobalAveragePool",
            1,
            1,
            UNARY_ATTRIBUTES,
            global_average_pool_shape,
        ),
    ]
}
