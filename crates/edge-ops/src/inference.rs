// SPDX-License-Identifier: Apache-2.0
use crate::attributes::Attributes;
use crate::definition::TensorInfo;
use edge_core::{DType, Error, Result, Shape};

fn operator_error(message: impl Into<String>) -> Error {
    Error::Operator(message.into())
}

fn require_dtype(info: &TensorInfo, allowed: &[DType], name: &str, position: &str) -> Result<()> {
    if allowed.contains(&info.dtype) {
        return Ok(());
    }
    let allowed_names = allowed
        .iter()
        .map(|dtype| dtype.name())
        .collect::<Vec<_>>()
        .join(", ");
    Err(Error::UnsupportedDataType(format!(
        "{name} {position} requires one of [{allowed_names}], got {}",
        info.dtype
    )))
}

fn same_shape_output(
    inputs: &[TensorInfo],
    allowed: &[DType],
    name: &str,
) -> Result<Vec<TensorInfo>> {
    require_dtype(&inputs[0], allowed, name, "input")?;
    Ok(vec![inputs[0].clone()])
}

/// Multidirectional NumPy/ONNX broadcasting for two static shapes.
pub fn broadcast_shape(left: &Shape, right: &Shape) -> Result<Shape> {
    let left_dims = left.dims();
    let right_dims = right.dims();
    let rank = left_dims.len().max(right_dims.len());
    let mut output = vec![0usize; rank];
    for output_index in 0..rank {
        let left_dim = if output_index < rank - left_dims.len() {
            1
        } else {
            left_dims[output_index - (rank - left_dims.len())]
        };
        let right_dim = if output_index < rank - right_dims.len() {
            1
        } else {
            right_dims[output_index - (rank - right_dims.len())]
        };
        output[output_index] = match (left_dim, right_dim) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => {
                return Err(operator_error(format!(
                    "shapes {left} and {right} are not broadcast-compatible"
                )))
            }
        };
    }
    Shape::new(output).map_err(|error| operator_error(error.to_string()))
}

/// Shape rule for Add and Mul: equal data types, multidirectional broadcasting.
pub fn infer_add_mul(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 2 {
        return Err(operator_error(format!(
            "Add/Mul expects 2 inputs, got {}",
            inputs.len()
        )));
    }
    let allowed = [DType::F32, DType::I32, DType::I64];
    require_dtype(&inputs[0], &allowed, "Add/Mul", "input 0")?;
    require_dtype(&inputs[1], &allowed, "Add/Mul", "input 1")?;
    if inputs[0].dtype != inputs[1].dtype {
        return Err(Error::UnsupportedDataType(format!(
            "Add/Mul inputs must have the same dtype, got {} and {}",
            inputs[0].dtype, inputs[1].dtype
        )));
    }
    let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape)?;
    Ok(vec![TensorInfo {
        dtype: inputs[0].dtype,
        shape,
    }])
}

/// Shape rule for NumPy-style MatMul, including vectors and batched broadcasting.
pub fn matmul_shape(left: &Shape, right: &Shape) -> Result<Shape> {
    let a_was_vector = left.rank() == 1;
    let b_was_vector = right.rank() == 1;
    if left.rank() == 0 || right.rank() == 0 {
        return Err(operator_error(format!(
            "MatMul requires rank >= 1 inputs, got {left} and {right}"
        )));
    }
    let mut a = left.dims().to_vec();
    let mut b = right.dims().to_vec();
    if a_was_vector {
        a.insert(0, 1);
    }
    if b_was_vector {
        b.push(1);
    }
    let a_rank = a.len();
    let b_rank = b.len();
    let k = a[a_rank - 1];
    let b_k = b[b_rank - 2];
    if k != b_k {
        return Err(operator_error(format!(
            "MatMul inner dimensions differ: {left} has K={k}, {right} has K={b_k}"
        )));
    }
    let a_batch = &a[..a_rank - 2];
    let b_batch = &b[..b_rank - 2];
    let batch_rank = a_batch.len().max(b_batch.len());
    let mut batch = Vec::with_capacity(batch_rank);
    for index in 0..batch_rank {
        let a_dim = if index < batch_rank - a_batch.len() {
            1
        } else {
            a_batch[index - (batch_rank - a_batch.len())]
        };
        let b_dim = if index < batch_rank - b_batch.len() {
            1
        } else {
            b_batch[index - (batch_rank - b_batch.len())]
        };
        batch.push(match (a_dim, b_dim) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => {
                return Err(operator_error(format!(
                    "MatMul batch dimensions are not broadcast-compatible: {left} and {right}"
                )))
            }
        });
    }
    let m = a[a_rank - 2];
    let n = b[b_rank - 1];
    let mut output = batch;
    if !a_was_vector {
        output.push(m);
    }
    if !b_was_vector {
        output.push(n);
    }
    Shape::new(output).map_err(|error| operator_error(error.to_string()))
}

/// Shape rule for MatMul: F32 only, rank >= 1, NumPy batch semantics.
pub fn infer_matmul(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 2 {
        return Err(operator_error(format!(
            "MatMul expects 2 inputs, got {}",
            inputs.len()
        )));
    }
    require_dtype(&inputs[0], &[DType::F32], "MatMul", "input 0")?;
    require_dtype(&inputs[1], &[DType::F32], "MatMul", "input 1")?;
    Ok(vec![TensorInfo {
        dtype: DType::F32,
        shape: matmul_shape(&inputs[0].shape, &inputs[1].shape)?,
    }])
}

/// Shape rule for ReLU: same shape as input, F32/I32/I64.
pub fn infer_relu(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(operator_error(format!(
            "ReLU expects 1 input, got {}",
            inputs.len()
        )));
    }
    same_shape_output(inputs, &[DType::F32, DType::I32, DType::I64], "ReLU")
}

/// Shape rule for Sigmoid: same shape as input, F32 only.
pub fn infer_sigmoid(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(operator_error(format!(
            "Sigmoid expects 1 input, got {}",
            inputs.len()
        )));
    }
    same_shape_output(inputs, &[DType::F32], "Sigmoid")
}

/// Read the optional Softmax `axis` attribute (default `-1`).
pub fn softmax_axis(attributes: &Attributes) -> Result<i64> {
    match attributes.get("axis") {
        Some(value) => value.as_int(),
        None => Ok(-1),
    }
}

/// Normalize a Softmax axis into `0..rank`, rejecting scalar or out-of-range axes.
pub fn normalize_softmax_axis(axis: i64, rank: usize) -> Result<usize> {
    if rank == 0 {
        return Err(operator_error(
            "Softmax requires rank >= 1; a scalar axis is undefined",
        ));
    }
    if axis < -(rank as i64) || axis >= rank as i64 {
        return Err(operator_error(format!(
            "Softmax axis {axis} is out of range for rank {rank}"
        )));
    }
    Ok(if axis < 0 {
        (axis + rank as i64) as usize
    } else {
        axis as usize
    })
}

/// Shape rule for Softmax (opset 13+ semantics): same shape, F32 only.
pub fn infer_softmax(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(operator_error(format!(
            "Softmax expects 1 input, got {}",
            inputs.len()
        )));
    }
    require_dtype(&inputs[0], &[DType::F32], "Softmax", "input")?;
    let axis = softmax_axis(attributes)?;
    let _ = normalize_softmax_axis(axis, inputs[0].shape.rank())?;
    Ok(vec![inputs[0].clone()])
}

/// Shape rule for Identity: same shape and dtype for every P0 dtype.
pub fn infer_identity(inputs: &[TensorInfo], _attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(operator_error(format!(
            "Identity expects 1 input, got {}",
            inputs.len()
        )));
    }
    Ok(vec![inputs[0].clone()])
}
