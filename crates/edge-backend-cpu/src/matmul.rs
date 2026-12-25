// SPDX-License-Identifier: Apache-2.0
use crate::{ensure_no_attributes, product};
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_engine::{Kernel, KernelContext};
use edge_ops::matmul_shape;
use std::sync::Arc;

/// F32 matrix multiplication with NumPy/ONNX vector and batched-broadcast rules.
pub(crate) struct MatMulKernel;

impl Kernel for MatMulKernel {
    fn name(&self) -> &'static str {
        "cpu-matmul"
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        ensure_no_attributes(context.attributes)?;
        if inputs.len() != 2 || outputs.len() != 1 {
            return Err(Error::Operator(format!(
                "MatMul expects 2 inputs and 1 output, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let left = &inputs[0];
        let right = &inputs[1];
        let output = &mut outputs[0];
        if left.dtype() != DType::F32 || right.dtype() != DType::F32 || output.dtype() != DType::F32
        {
            return Err(Error::UnsupportedDataType(format!(
                "MatMul supports only f32, got {}, {}, {}",
                left.dtype(),
                right.dtype(),
                output.dtype()
            )));
        }
        let expected = matmul_shape(left.shape(), right.shape())?;
        if output.shape() != &expected {
            return Err(Error::InvalidShape(format!(
                "MatMul output shape {} does not match inferred shape {expected}",
                output.shape()
            )));
        }

        let left_vector = left.rank() == 1;
        let right_vector = right.rank() == 1;
        let mut a_dims = left.shape().dims().to_vec();
        let mut b_dims = right.shape().dims().to_vec();
        if left_vector {
            a_dims.insert(0, 1);
        }
        if right_vector {
            b_dims.push(1);
        }
        let a_rank = a_dims.len();
        let b_rank = b_dims.len();
        let m = a_dims[a_rank - 2];
        let k = a_dims[a_rank - 1];
        let n = b_dims[b_rank - 1];
        let a_batch = &a_dims[..a_rank - 2];
        let b_batch = &b_dims[..b_rank - 2];
        let batch_rank = a_batch.len().max(b_batch.len());
        let mut batch_dims = Vec::with_capacity(batch_rank);
        for axis in 0..batch_rank {
            let a_dim = if axis < batch_rank - a_batch.len() {
                1
            } else {
                a_batch[axis - (batch_rank - a_batch.len())]
            };
            let b_dim = if axis < batch_rank - b_batch.len() {
                1
            } else {
                b_batch[axis - (batch_rank - b_batch.len())]
            };
            batch_dims.push(if a_dim == 1 { b_dim } else { a_dim });
        }
        let batch_count = product(&batch_dims)?;
        let matrix_elements = product(&[m, n])?;
        let output_elements = batch_count
            .checked_mul(matrix_elements)
            .ok_or_else(|| Error::InvalidShape("MatMul output size overflow".into()))?;
        if output_elements != output.num_elements() || output_elements != expected.num_elements() {
            return Err(Error::Internal(format!(
                "MatMul element count mismatch: padded={output_elements}, actual={}, inferred={}",
                output.num_elements(),
                expected.num_elements()
            )));
        }
        let a_data = left.as_f32()?;
        let b_data = right.as_f32()?;
        let out_data = output.as_f32_mut()?;
        if batch_count == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let a_batch_strides = edge_core::Layout::contiguous(&Shape::new(a_batch)?)
            .strides()
            .to_vec();
        let b_batch_strides = edge_core::Layout::contiguous(&Shape::new(b_batch)?)
            .strides()
            .to_vec();

        for batch_index in 0..batch_count {
            let a_batch_index =
                broadcast_batch_offset(batch_index, &batch_dims, a_batch, &a_batch_strides)?;
            let b_batch_index =
                broadcast_batch_offset(batch_index, &batch_dims, b_batch, &b_batch_strides)?;
            let a_base = a_batch_index
                .checked_mul(m * k)
                .ok_or_else(|| Error::InvalidShape("MatMul offset overflow".into()))?;
            let b_base = b_batch_index
                .checked_mul(k * n)
                .ok_or_else(|| Error::InvalidShape("MatMul offset overflow".into()))?;
            let out_base = batch_index
                .checked_mul(matrix_elements)
                .ok_or_else(|| Error::InvalidShape("MatMul offset overflow".into()))?;
            // Zero the batch tile, then accumulate one K slice at a time. This is
            // a cache-friendlier loop order and preserves ascending-K summation
            // for each output element.
            for value in &mut out_data[out_base..out_base + matrix_elements] {
                *value = 0.0;
            }
            for row in 0..m {
                let a_row = a_base + row * k;
                let out_row = out_base + row * n;
                for inner in 0..k {
                    let a_value = a_data[a_row + inner];
                    let b_row = b_base + inner * n;
                    for column in 0..n {
                        out_data[out_row + column] += a_value * b_data[b_row + column];
                    }
                }
            }
        }
        Ok(())
    }
}

fn broadcast_batch_offset(
    linear: usize,
    batch_dims: &[usize],
    operand_batch_dims: &[usize],
    operand_strides: &[usize],
) -> Result<usize> {
    if operand_batch_dims.is_empty() {
        return Ok(0);
    }
    let offset_rank = batch_dims.len() - operand_batch_dims.len();
    let mut remaining = linear;
    let mut offset = 0usize;
    for axis in (0..batch_dims.len()).rev() {
        let dim = batch_dims[axis];
        let coordinate = remaining % dim;
        remaining /= dim;
        if axis < offset_rank {
            continue;
        }
        let operand_axis = axis - offset_rank;
        if operand_batch_dims[operand_axis] != 1 {
            offset += coordinate * operand_strides[operand_axis];
        }
    }
    Ok(offset)
}
