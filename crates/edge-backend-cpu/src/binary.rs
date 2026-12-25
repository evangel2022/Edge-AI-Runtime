// SPDX-License-Identifier: Apache-2.0
use crate::{ensure_no_attributes, product};
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_engine::{Kernel, KernelContext};
use edge_ops::broadcast_shape;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
enum BinaryOperation {
    Add,
    Mul,
}

/// Add or Mul with NumPy/ONNX multidirectional broadcasting.
pub(crate) struct BinaryKernel {
    operation: BinaryOperation,
}

impl BinaryKernel {
    pub(crate) fn add() -> Self {
        Self {
            operation: BinaryOperation::Add,
        }
    }

    pub(crate) fn mul() -> Self {
        Self {
            operation: BinaryOperation::Mul,
        }
    }
}

impl Kernel for BinaryKernel {
    fn name(&self) -> &'static str {
        match self.operation {
            BinaryOperation::Add => "cpu-add",
            BinaryOperation::Mul => "cpu-mul",
        }
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        ensure_no_attributes(context.attributes)?;
        let (left, right, output) = binary_operands(inputs, outputs, context.op_type)?;
        let expected = broadcast_shape(left.shape(), right.shape())?;
        ensure_output_shape(output, &expected)?;
        let dtype = left.dtype();
        if DType::U8 == dtype {
            return Err(Error::UnsupportedDataType(format!(
                "{} does not support u8 in P0; supported dtypes are f32, i32, i64",
                context.op_type
            )));
        }
        if right.dtype() != dtype || output.dtype() != dtype {
            return Err(Error::UnsupportedDataType(format!(
                "{} requires matching dtypes, got {}, {}, {}",
                context.op_type,
                left.dtype(),
                right.dtype(),
                output.dtype()
            )));
        }
        match dtype {
            DType::F32 => {
                let function: fn(f32, f32) -> f32 = match self.operation {
                    BinaryOperation::Add => |a, b| a + b,
                    BinaryOperation::Mul => |a, b| a * b,
                };
                binary_loop(
                    left.as_f32()?,
                    right.as_f32()?,
                    output.as_f32_mut()?,
                    left.shape(),
                    right.shape(),
                    &expected,
                    function,
                )
            }
            DType::I32 => {
                let function: fn(i32, i32) -> i32 = match self.operation {
                    BinaryOperation::Add => i32::wrapping_add,
                    BinaryOperation::Mul => i32::wrapping_mul,
                };
                binary_loop(
                    left.as_i32()?,
                    right.as_i32()?,
                    output.as_i32_mut()?,
                    left.shape(),
                    right.shape(),
                    &expected,
                    function,
                )
            }
            DType::I64 => {
                let function: fn(i64, i64) -> i64 = match self.operation {
                    BinaryOperation::Add => i64::wrapping_add,
                    BinaryOperation::Mul => i64::wrapping_mul,
                };
                binary_loop(
                    left.as_i64()?,
                    right.as_i64()?,
                    output.as_i64_mut()?,
                    left.shape(),
                    right.shape(),
                    &expected,
                    function,
                )
            }
            DType::U8 => unreachable!("u8 rejected above"),
        }
    }
}

fn binary_loop<T: Copy>(
    left: &[T],
    right: &[T],
    output: &mut [T],
    left_shape: &Shape,
    right_shape: &Shape,
    output_shape: &Shape,
    function: fn(T, T) -> T,
) -> Result<()> {
    let count = product(output_shape.dims())?;
    if count == 0 {
        return Ok(());
    }
    if left.len() != left_shape.num_elements()
        || right.len() != right_shape.num_elements()
        || output.len() != count
    {
        return Err(Error::Internal(
            "binary kernel received slices inconsistent with tensor shapes".into(),
        ));
    }
    // Fast path: equal shapes need no coordinate decomposition or division.
    // This is the common case for MLP affine layers and is measurably faster
    // than the general broadcasting loop below.
    if left_shape == right_shape && output_shape == left_shape {
        for (index, slot) in output.iter_mut().enumerate() {
            *slot = function(left[index], right[index]);
        }
        return Ok(());
    }
    let left_strides = edge_core::Layout::contiguous(left_shape).strides().to_vec();
    let right_strides = edge_core::Layout::contiguous(right_shape)
        .strides()
        .to_vec();
    let out_rank = output_shape.rank();
    let out_dims = output_shape.dims();
    for (linear, slot) in output.iter_mut().enumerate() {
        let mut remaining = linear;
        let mut left_index = 0usize;
        let mut right_index = 0usize;
        for axis in (0..out_rank).rev() {
            let dim = out_dims[axis];
            let coordinate = remaining % dim;
            remaining /= dim;
            if axis + left_shape.rank() >= out_rank {
                let left_axis = axis + left_shape.rank() - out_rank;
                if left_shape.dims()[left_axis] != 1 {
                    left_index += coordinate * left_strides[left_axis];
                }
            }
            if axis + right_shape.rank() >= out_rank {
                let right_axis = axis + right_shape.rank() - out_rank;
                if right_shape.dims()[right_axis] != 1 {
                    right_index += coordinate * right_strides[right_axis];
                }
            }
        }
        *slot = function(left[left_index], right[right_index]);
    }
    Ok(())
}

fn binary_operands<'a>(
    inputs: &'a [Arc<Tensor>],
    outputs: &'a mut [Tensor],
    op_type: &str,
) -> Result<(&'a Arc<Tensor>, &'a Arc<Tensor>, &'a mut Tensor)> {
    if inputs.len() != 2 {
        return Err(Error::Operator(format!(
            "{op_type} expects 2 inputs, got {}",
            inputs.len()
        )));
    }
    if outputs.len() != 1 {
        return Err(Error::Operator(format!(
            "{op_type} expects 1 output, got {}",
            outputs.len()
        )));
    }
    Ok((&inputs[0], &inputs[1], &mut outputs[0]))
}

fn ensure_output_shape(output: &Tensor, expected: &Shape) -> Result<()> {
    if output.shape() != expected {
        return Err(Error::InvalidShape(format!(
            "kernel output shape {} does not match inferred shape {expected}",
            output.shape()
        )));
    }
    Ok(())
}
