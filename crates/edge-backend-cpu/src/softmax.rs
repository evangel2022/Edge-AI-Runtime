// SPDX-License-Identifier: Apache-2.0
use crate::{product, unary::unary_operands};
use edge_core::{DType, Error, Result, Tensor};
use edge_engine::{Kernel, KernelContext};
use edge_ops::{normalize_softmax_axis, softmax_axis};
use std::sync::Arc;

/// F32 Softmax with stable max-subtraction. Axis follows ONNX opset 13+ semantics:
/// normalization is over exactly the selected axis, for each outer/inner slice.
pub(crate) struct SoftmaxKernel;

impl Kernel for SoftmaxKernel {
    fn name(&self) -> &'static str {
        "cpu-softmax"
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        for (name, value) in context.attributes {
            if name != "axis" || !matches!(value, edge_ops::AttributeValue::Int(_)) {
                return Err(Error::Operator(format!(
                    "Softmax attribute '{name}' is unsupported or has the wrong type"
                )));
            }
        }
        let (input, output) = unary_operands(inputs, outputs, context.op_type)?;
        if input.dtype() != DType::F32 || output.dtype() != DType::F32 {
            return Err(Error::UnsupportedDataType(format!(
                "Softmax supports only f32, got {} -> {}",
                input.dtype(),
                output.dtype()
            )));
        }
        if input.shape() != output.shape() {
            return Err(Error::InvalidShape(format!(
                "Softmax requires equal input/output shapes, got {} and {}",
                input.shape(),
                output.shape()
            )));
        }
        let axis = normalize_softmax_axis(softmax_axis(context.attributes)?, input.rank())?;
        let dims = input.shape().dims();
        let outer = product(&dims[..axis])?;
        let axis_size = dims[axis];
        let inner = product(&dims[axis + 1..])?;
        let count = outer
            .checked_mul(axis_size)
            .and_then(|value| value.checked_mul(inner))
            .ok_or_else(|| Error::InvalidShape("Softmax element count overflow".into()))?;
        let source = input.as_f32()?;
        let target = output.as_f32_mut()?;
        if count == 0 {
            return Ok(());
        }
        debug_assert_eq!(source.len(), count);
        debug_assert_eq!(target.len(), count);

        for outer_index in 0..outer {
            for inner_index in 0..inner {
                let base = outer_index * axis_size * inner + inner_index;
                let mut maximum = f32::NEG_INFINITY;
                let mut saw_nan = false;
                for lane in 0..axis_size {
                    let value = source[base + lane * inner];
                    if value.is_nan() {
                        saw_nan = true;
                    } else if value > maximum {
                        maximum = value;
                    }
                }
                if saw_nan || maximum == f32::NEG_INFINITY {
                    // NaN anywhere in a slice propagates; an all -infinity slice
                    // has no finite normalization and yields NaN, not fabricated 0.
                    for lane in 0..axis_size {
                        target[base + lane * inner] = f32::NAN;
                    }
                    continue;
                }
                let mut sum = 0.0f32;
                for lane in 0..axis_size {
                    let shifted = (source[base + lane * inner] - maximum).exp();
                    target[base + lane * inner] = shifted;
                    sum += shifted;
                }
                if !sum.is_finite() || sum == 0.0 {
                    for lane in 0..axis_size {
                        target[base + lane * inner] = f32::NAN;
                    }
                } else {
                    for lane in 0..axis_size {
                        target[base + lane * inner] /= sum;
                    }
                }
            }
        }
        Ok(())
    }
}
