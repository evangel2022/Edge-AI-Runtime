// SPDX-License-Identifier: Apache-2.0
use crate::{ensure_no_attributes, product};
use edge_core::{DType, Error, Result, Tensor};
use edge_engine::{Kernel, KernelContext};
use std::sync::Arc;

/// Elementwise ReLU for f32/i32/i64.
pub(crate) struct ReluKernel;

impl Kernel for ReluKernel {
    fn name(&self) -> &'static str {
        "cpu-relu"
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        ensure_no_attributes(context.attributes)?;
        let (input, output) = unary_operands(inputs, outputs, context.op_type)?;
        ensure_same_shape(input, output, context.op_type)?;
        match input.dtype() {
            DType::F32 => {
                let source = input.as_f32()?;
                let target = output.as_f32_mut()?;
                for (value, slot) in source.iter().zip(target.iter_mut()) {
                    // ONNX defines ReLU as max(0, x). NaN is not ordered; P0
                    // maps it to 0.0 (same as f32::max(0.0, NaN)).
                    *slot = if *value > 0.0 { *value } else { 0.0 };
                }
                Ok(())
            }
            DType::I32 => {
                let source = input.as_i32()?;
                let target = output.as_i32_mut()?;
                for (value, slot) in source.iter().zip(target.iter_mut()) {
                    *slot = (*value).max(0);
                }
                Ok(())
            }
            DType::I64 => {
                let source = input.as_i64()?;
                let target = output.as_i64_mut()?;
                for (value, slot) in source.iter().zip(target.iter_mut()) {
                    *slot = (*value).max(0);
                }
                Ok(())
            }
            DType::U8 => Err(Error::UnsupportedDataType(
                "ReLU supports f32, i32 and i64; u8 is not supported in P0".into(),
            )),
        }
    }
}

/// Numerically stable sigmoid for f32.
pub(crate) struct SigmoidKernel;

impl Kernel for SigmoidKernel {
    fn name(&self) -> &'static str {
        "cpu-sigmoid"
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        ensure_no_attributes(context.attributes)?;
        let (input, output) = unary_operands(inputs, outputs, context.op_type)?;
        ensure_same_shape(input, output, context.op_type)?;
        if input.dtype() != DType::F32 || output.dtype() != DType::F32 {
            return Err(Error::UnsupportedDataType(format!(
                "Sigmoid supports only f32, got {} -> {}",
                input.dtype(),
                output.dtype()
            )));
        }
        let source = input.as_f32()?;
        let target = output.as_f32_mut()?;
        for (value, slot) in source.iter().zip(target.iter_mut()) {
            *slot = stable_sigmoid(*value);
        }
        Ok(())
    }
}

pub(crate) fn stable_sigmoid(value: f32) -> f32 {
    if value.is_nan() {
        return f32::NAN;
    }
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

pub(crate) fn unary_operands<'a>(
    inputs: &'a [Arc<Tensor>],
    outputs: &'a mut [Tensor],
    op_type: &str,
) -> Result<(&'a Arc<Tensor>, &'a mut Tensor)> {
    if inputs.len() != 1 {
        return Err(Error::Operator(format!(
            "{op_type} expects 1 input, got {}",
            inputs.len()
        )));
    }
    if outputs.len() != 1 {
        return Err(Error::Operator(format!(
            "{op_type} expects 1 output, got {}",
            outputs.len()
        )));
    }
    let input = &inputs[0];
    let _ = product(input.shape().dims())?;
    Ok((input, &mut outputs[0]))
}

fn ensure_same_shape(input: &Tensor, output: &Tensor, op_type: &str) -> Result<()> {
    if input.shape() != output.shape() {
        return Err(Error::InvalidShape(format!(
            "{op_type} requires equal input/output shapes, got {} and {}",
            input.shape(),
            output.shape()
        )));
    }
    Ok(())
}
