// SPDX-License-Identifier: Apache-2.0
//! P1 ONNX compatibility kernels. These are safe scalar implementations; shape
//! and attribute validation is shared with the operator definitions, and each
//! kernel performs defensive checks for direct use in tests.

use crate::product;
use edge_core::{DType, Error, Layout, Result, Shape, Tensor};
use edge_engine::{Kernel, KernelContext, KernelRegistry};
use edge_ops::{AttributeValue, Attributes};
use std::sync::Arc;

fn attributes_are_known(context: &KernelContext<'_>, allowed: &[&str]) -> Result<()> {
    for name in context.attributes.keys() {
        if !allowed.contains(&name.as_str()) {
            return Err(Error::Operator(format!(
                "{} does not accept attribute '{name}'",
                context.op_type
            )));
        }
    }
    Ok(())
}

fn int_attr(attributes: &Attributes, name: &str, default: i64) -> Result<i64> {
    match attributes.get(name) {
        Some(value) => value.as_int(),
        None => Ok(default),
    }
}

fn ints_attr(attributes: &Attributes, name: &str) -> Result<Option<Vec<i64>>> {
    match attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Ok(Some(values.clone())),
        Some(_) => Err(Error::Operator(format!(
            "attribute '{name}' must be an integer list"
        ))),
        None => Ok(None),
    }
}

fn float_attr(attributes: &Attributes, name: &str, default: f32) -> Result<f32> {
    match attributes.get(name) {
        Some(AttributeValue::Float(value)) => Ok(*value),
        Some(_) => Err(Error::Operator(format!(
            "attribute '{name}' must be a float"
        ))),
        None => Ok(default),
    }
}

fn copy_flat_values(input: &Tensor, output: &mut Tensor) -> Result<()> {
    if input.dtype() != output.dtype() {
        return Err(Error::UnsupportedDataType(format!(
            "copy dtype mismatch: {} -> {}",
            input.dtype(),
            output.dtype()
        )));
    }
    if input.num_elements() != output.num_elements() {
        return Err(Error::InvalidShape(format!(
            "copy element count mismatch: {} -> {}",
            input.num_elements(),
            output.num_elements()
        )));
    }
    if !input.is_contiguous() || !output.is_contiguous() {
        return Err(Error::InvalidArgument(
            "optimized reshape/flatten copy requires contiguous tensors".into(),
        ));
    }
    match input.dtype() {
        DType::F32 => output.as_f32_mut()?.copy_from_slice(input.as_f32()?),
        DType::I32 => output.as_i32_mut()?.copy_from_slice(input.as_i32()?),
        DType::I64 => output.as_i64_mut()?.copy_from_slice(input.as_i64()?),
        DType::U8 => output.as_u8_mut()?.copy_from_slice(input.as_u8()?),
    }
    Ok(())
}

pub(crate) struct ReshapeKernel;
impl Kernel for ReshapeKernel {
    fn name(&self) -> &'static str {
        "cpu-reshape"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["shape"])?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(
                "Reshape expects one input and one output".into(),
            ));
        }
        if ints_attr(context.attributes, "shape")?.is_none() {
            return Err(Error::Operator(
                "Reshape requires integer-list attribute 'shape'".into(),
            ));
        }
        copy_flat_values(&inputs[0], &mut outputs[0])
    }
}

pub(crate) struct FlattenKernel;
impl Kernel for FlattenKernel {
    fn name(&self) -> &'static str {
        "cpu-flatten"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["axis"])?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(
                "Flatten expects one input and one output".into(),
            ));
        }
        let _ = int_attr(context.attributes, "axis", 1)?;
        copy_flat_values(&inputs[0], &mut outputs[0])
    }
}

pub(crate) struct TransposeKernel;
impl Kernel for TransposeKernel {
    fn name(&self) -> &'static str {
        "cpu-transpose"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["perm"])?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(
                "Transpose expects one input and one output".into(),
            ));
        }
        let input = &inputs[0];
        let rank = input.rank();
        let permutation: Vec<usize> = match ints_attr(context.attributes, "perm")? {
            Some(values) => values
                .into_iter()
                .map(|value| {
                    usize::try_from(value).map_err(|_| {
                        Error::Operator(format!("Transpose perm axis {value} is negative"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            None => (0..rank).rev().collect(),
        };
        let view = input.as_ref().clone().transpose(&permutation)?;
        if view.shape() != outputs[0].shape() {
            return Err(Error::InvalidShape(format!(
                "Transpose output shape {} does not match permuted shape {}",
                outputs[0].shape(),
                view.shape()
            )));
        }
        outputs[0].copy_from(&view)
    }
}

pub(crate) struct ConcatKernel;
impl Kernel for ConcatKernel {
    fn name(&self) -> &'static str {
        "cpu-concat"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["axis"])?;
        if inputs.is_empty() || outputs.len() != 1 {
            return Err(Error::Operator(
                "Concat expects at least one input and one output".into(),
            ));
        }
        let output = &mut outputs[0];
        let rank = inputs[0].rank();
        if rank == 0 {
            return Err(Error::Operator("Concat requires rank >= 1".into()));
        }
        let raw_axis = attributes_required_int(context.attributes, "axis")?;
        let axis = if raw_axis < 0 {
            raw_axis + rank as i64
        } else {
            raw_axis
        };
        if axis < 0 || axis >= rank as i64 {
            return Err(Error::Operator(format!(
                "Concat axis {raw_axis} is out of range for rank {rank}"
            )));
        }
        let axis = axis as usize;
        let reference_dims = inputs[0].shape().dims();
        let mut axis_sizes = Vec::with_capacity(inputs.len());
        let mut output_dims = reference_dims.to_vec();
        let mut axis_sum = 0usize;
        for (index, input) in inputs.iter().enumerate() {
            if input.rank() != rank || input.dtype() != inputs[0].dtype() {
                return Err(Error::Operator(format!(
                    "Concat input {index} has incompatible rank or dtype"
                )));
            }
            for (dimension, (&expected, &actual)) in
                reference_dims.iter().zip(input.shape().dims()).enumerate()
            {
                if dimension != axis && expected != actual {
                    return Err(Error::Operator(format!(
                        "Concat non-axis dimension {dimension} differs"
                    )));
                }
            }
            axis_sum = axis_sum
                .checked_add(input.shape().dims()[axis])
                .ok_or_else(|| Error::Operator("Concat axis sum overflows".into()))?;
            axis_sizes.push(input.shape().dims()[axis]);
        }
        output_dims[axis] = axis_sum;
        let expected =
            Shape::new(output_dims).map_err(|error| Error::Operator(error.to_string()))?;
        if output.shape() != &expected {
            return Err(Error::InvalidShape(format!(
                "Concat output shape {} does not match inferred shape {expected}",
                output.shape()
            )));
        }
        let outer = product(&reference_dims[..axis])?;
        let inner = product(&reference_dims[axis + 1..])?;
        let output_data_len = output.num_elements();
        match output.dtype() {
            DType::F32 => concat_flat(
                &inputs
                    .iter()
                    .map(|input| input.as_f32())
                    .collect::<Result<Vec<_>>>()?,
                output.as_f32_mut()?,
                outer,
                inner,
                &axis_sizes,
                output_data_len,
            ),
            DType::I32 => concat_flat(
                &inputs
                    .iter()
                    .map(|input| input.as_i32())
                    .collect::<Result<Vec<_>>>()?,
                output.as_i32_mut()?,
                outer,
                inner,
                &axis_sizes,
                output_data_len,
            ),
            DType::I64 => concat_flat(
                &inputs
                    .iter()
                    .map(|input| input.as_i64())
                    .collect::<Result<Vec<_>>>()?,
                output.as_i64_mut()?,
                outer,
                inner,
                &axis_sizes,
                output_data_len,
            ),
            DType::U8 => concat_flat(
                &inputs
                    .iter()
                    .map(|input| input.as_u8())
                    .collect::<Result<Vec<_>>>()?,
                output.as_u8_mut()?,
                outer,
                inner,
                &axis_sizes,
                output_data_len,
            ),
        }
    }
}

fn attributes_required_int(attributes: &Attributes, name: &str) -> Result<i64> {
    attributes
        .get(name)
        .ok_or_else(|| Error::Operator(format!("missing required attribute '{name}'")))?
        .as_int()
}

fn concat_flat<T: Copy>(
    inputs: &[&[T]],
    output: &mut [T],
    outer: usize,
    inner: usize,
    axis_sizes: &[usize],
    output_len: usize,
) -> Result<()> {
    if output.len() != output_len {
        return Err(Error::Internal(
            "Concat output slice length does not match tensor".into(),
        ));
    }
    let output_axis = axis_sizes.iter().copied().sum::<usize>();
    let row_width = output_axis
        .checked_mul(inner)
        .ok_or_else(|| Error::Operator("Concat row width overflows".into()))?;
    for outer_index in 0..outer {
        let output_row = &mut output[outer_index * row_width..(outer_index + 1) * row_width];
        let mut column_offset = 0usize;
        for (input, &axis_size) in inputs.iter().zip(axis_sizes) {
            let input_width = axis_size * inner;
            let start = outer_index * input_width;
            let end = start + input_width;
            let source = input.get(start..end).ok_or_else(|| {
                Error::Internal("Concat input slice is shorter than its shape".into())
            })?;
            let target_start = column_offset * inner;
            output_row[target_start..target_start + input_width].copy_from_slice(source);
            column_offset += axis_size;
        }
    }
    Ok(())
}

pub(crate) struct GemmKernel;
impl Kernel for GemmKernel {
    fn name(&self) -> &'static str {
        "cpu-gemm"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["alpha", "beta", "transA", "transB"])?;
        if !(2..=3).contains(&inputs.len()) || outputs.len() != 1 {
            return Err(Error::Operator(
                "Gemm expects 2 or 3 inputs and one output".into(),
            ));
        }
        for (index, input) in inputs.iter().enumerate() {
            if input.dtype() != DType::F32 {
                return Err(Error::UnsupportedDataType(format!(
                    "Gemm input {index} must be f32, got {}",
                    input.dtype()
                )));
            }
        }
        if inputs[0].rank() != 2 || inputs[1].rank() != 2 {
            return Err(Error::Operator("Gemm A and B must be rank 2".into()));
        }
        let alpha = float_attr(context.attributes, "alpha", 1.0)?;
        let beta = float_attr(context.attributes, "beta", 1.0)?;
        let trans_a = int_attr(context.attributes, "transA", 0)?;
        let trans_b = int_attr(context.attributes, "transB", 0)?;
        if !(0..=1).contains(&trans_a) || !(0..=1).contains(&trans_b) {
            return Err(Error::Operator("Gemm transA/transB must be 0 or 1".into()));
        }
        let a_dims = inputs[0].shape().dims();
        let b_dims = inputs[1].shape().dims();
        let (m, k_a) = if trans_a == 0 {
            (a_dims[0], a_dims[1])
        } else {
            (a_dims[1], a_dims[0])
        };
        let (k_b, n) = if trans_b == 0 {
            (b_dims[0], b_dims[1])
        } else {
            (b_dims[1], b_dims[0])
        };
        if k_a != k_b {
            return Err(Error::InvalidShape(format!(
                "Gemm inner dimensions differ: K={k_a} vs K={k_b}"
            )));
        }
        let expected = Shape::new([m, n]).map_err(|error| Error::Operator(error.to_string()))?;
        let output = &mut outputs[0];
        if output.shape() != &expected {
            return Err(Error::InvalidShape(format!(
                "Gemm output shape {} does not match [{m},{n}]",
                output.shape()
            )));
        }
        if let Some(c) = inputs.get(2) {
            if c.dtype() != DType::F32 {
                return Err(Error::UnsupportedDataType("Gemm C must be f32".into()));
            }
            if c.rank() > 2 {
                return Err(Error::InvalidShape(
                    "Gemm C must have rank 0, 1 or 2".into(),
                ));
            }
            let aligned = c.shape().dims();
            let offset = 2usize.saturating_sub(aligned.len());
            for (compact_axis, &dim) in aligned.iter().enumerate() {
                let target = if compact_axis == 0 && aligned.len() == 2 {
                    m
                } else {
                    n
                };
                let _ = offset;
                if dim != 1 && dim != target {
                    return Err(Error::InvalidShape(format!(
                        "Gemm C shape {} cannot broadcast to [{m},{n}]",
                        c.shape()
                    )));
                }
            }
            if aligned.len() == 2 && aligned[0] != 1 && aligned[0] != m {
                return Err(Error::InvalidShape(format!(
                    "Gemm C shape {} cannot broadcast to [{m},{n}]",
                    c.shape()
                )));
            }
        }
        let a = inputs[0].as_f32()?;
        let b = inputs[1].as_f32()?;
        let c = inputs.get(2).map(|tensor| tensor.as_f32()).transpose()?;
        let c_shape = inputs.get(2).map(|tensor| tensor.shape());
        let output_data = output.as_f32_mut()?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        for row in 0..m {
            for column in 0..n {
                let mut sum = 0.0f32;
                for inner in 0..k_a {
                    let a_value = if trans_a == 0 {
                        a[row * k_a + inner]
                    } else {
                        a[inner * m + row]
                    };
                    let b_value = if trans_b == 0 {
                        b[inner * n + column]
                    } else {
                        b[column * k_b + inner]
                    };
                    sum += a_value * b_value;
                }
                let mut value = alpha * sum;
                if let (Some(c_data), Some(c_shape)) = (c, c_shape) {
                    let strides = Layout::contiguous(c_shape).strides().to_vec();
                    let aligned = c_shape.dims();
                    let offset = 2usize.saturating_sub(aligned.len());
                    let mut c_index = 0usize;
                    for axis in 0..aligned.len() {
                        let dim = aligned[axis];
                        if dim != 1 {
                            let coordinate = if axis + offset == 0 { row } else { column };
                            c_index += coordinate * strides[axis];
                        }
                    }
                    value += beta * c_data[c_index];
                }
                output_data[row * n + column] = value;
            }
        }
        Ok(())
    }
}

pub(crate) struct ReduceMeanKernel;
impl Kernel for ReduceMeanKernel {
    fn name(&self) -> &'static str {
        "cpu-reduce-mean"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &["axes", "keepdims"])?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(
                "ReduceMean expects one input and one output".into(),
            ));
        }
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype() != DType::F32 || output.dtype() != DType::F32 {
            return Err(Error::UnsupportedDataType(
                "ReduceMean supports only f32".into(),
            ));
        }
        let rank = input.rank();
        let raw_axes = ints_attr(context.attributes, "axes")?.unwrap_or_default();
        let axes: Vec<usize> = if raw_axes.is_empty() {
            (0..rank).collect()
        } else {
            normalize_axes(&raw_axes, rank)?
        };
        let keepdims = int_attr(context.attributes, "keepdims", 1)?;
        if keepdims != 0 && keepdims != 1 {
            return Err(Error::Operator("ReduceMean keepdims must be 0 or 1".into()));
        }
        let input_dims = input.shape().dims();
        let mut expected_dims = Vec::with_capacity(rank);
        for (axis, &dim) in input_dims.iter().enumerate() {
            if axes.contains(&axis) {
                if keepdims == 1 {
                    expected_dims.push(1);
                }
            } else {
                expected_dims.push(dim);
            }
        }
        let expected =
            Shape::new(expected_dims).map_err(|error| Error::Operator(error.to_string()))?;
        if output.shape() != &expected {
            return Err(Error::InvalidShape(format!(
                "ReduceMean output shape {} does not match inferred shape {expected}",
                output.shape()
            )));
        }
        let reduced_count = product(
            &axes
                .iter()
                .map(|&axis| input_dims[axis])
                .collect::<Vec<_>>(),
        )?;
        let output_data = output.as_f32_mut()?;
        if reduced_count == 0 {
            output_data.fill(f32::NAN);
            return Ok(());
        }
        if output_data.is_empty() {
            return Ok(());
        }
        output_data.fill(0.0);
        let input_data = input.as_f32()?;
        let output_strides = Layout::contiguous(&expected).strides().to_vec();
        for (linear, &value) in input_data.iter().enumerate() {
            let mut remaining = linear;
            let mut output_index = 0usize;
            for axis in (0..rank).rev() {
                let dim = input_dims[axis];
                let coordinate = remaining % dim;
                remaining /= dim;
                if axes.contains(&axis) {
                    if keepdims == 1 {
                        // coordinate 0 -> contributes nothing to the index
                    }
                    continue;
                }
                let output_axis = if keepdims == 1 {
                    axis
                } else {
                    axis - axes.iter().filter(|&&reduced| reduced < axis).count()
                };
                output_index += coordinate * output_strides[output_axis];
            }
            output_data[output_index] += value;
        }
        let divisor = reduced_count as f32;
        for value in output_data.iter_mut() {
            *value /= divisor;
        }
        Ok(())
    }
}

fn normalize_axes(raw_axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    let mut axes = Vec::with_capacity(raw_axes.len());
    let mut seen = vec![false; rank];
    for &raw in raw_axes {
        let axis = if raw < 0 { raw + rank as i64 } else { raw };
        if axis < 0 || axis >= rank as i64 {
            return Err(Error::Operator(format!(
                "ReduceMean axis {raw} is out of range for rank {rank}"
            )));
        }
        let axis = axis as usize;
        if seen[axis] {
            return Err(Error::Operator(format!(
                "ReduceMean contains duplicate axis {raw}"
            )));
        }
        seen[axis] = true;
        axes.push(axis);
    }
    axes.sort_unstable();
    Ok(axes)
}

pub(crate) struct GlobalAveragePoolKernel;
impl Kernel for GlobalAveragePoolKernel {
    fn name(&self) -> &'static str {
        "cpu-global-average-pool"
    }
    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        attributes_are_known(context, &[])?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(
                "GlobalAveragePool expects one input and one output".into(),
            ));
        }
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype() != DType::F32 || output.dtype() != DType::F32 {
            return Err(Error::UnsupportedDataType(
                "GlobalAveragePool supports only f32".into(),
            ));
        }
        let dims = input.shape().dims();
        if dims.len() < 3 {
            return Err(Error::Operator(
                "GlobalAveragePool requires rank >= 3".into(),
            ));
        }
        let mut expected_dims = dims.to_vec();
        for dim in &mut expected_dims[2..] {
            *dim = 1;
        }
        let expected =
            Shape::new(expected_dims).map_err(|error| Error::Operator(error.to_string()))?;
        if output.shape() != &expected {
            return Err(Error::InvalidShape(format!(
                "GlobalAveragePool output shape {} does not match {expected}",
                output.shape()
            )));
        }
        let channels = product(&dims[..2])?;
        let spatial = product(&dims[2..])?;
        let input_data = input.as_f32()?;
        let output_data = output.as_f32_mut()?;
        if channels == 0 {
            return Ok(());
        }
        if spatial == 0 {
            output_data.fill(f32::NAN);
            return Ok(());
        }
        for (channel, output_value) in output_data.iter_mut().enumerate().take(channels) {
            let start = channel * spatial;
            let sum: f32 = input_data[start..start + spatial].iter().sum();
            *output_value = sum / spatial as f32;
        }
        Ok(())
    }
}

pub(crate) fn register_p1_kernels(registry: &mut KernelRegistry) -> Result<()> {
    registry.register("Reshape", Arc::new(ReshapeKernel))?;
    registry.register("Transpose", Arc::new(TransposeKernel))?;
    registry.register("Flatten", Arc::new(FlattenKernel))?;
    registry.register("Concat", Arc::new(ConcatKernel))?;
    registry.register("Gemm", Arc::new(GemmKernel))?;
    registry.register("ReduceMean", Arc::new(ReduceMeanKernel))?;
    registry.register("GlobalAveragePool", Arc::new(GlobalAveragePoolKernel))?;
    Ok(())
}
