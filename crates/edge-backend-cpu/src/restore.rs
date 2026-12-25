// SPDX-License-Identifier: Apache-2.0
use edge_core::{Error, Result, Tensor};
use edge_engine::{Kernel, KernelContext};
use std::sync::Arc;

/// Identity with a real copy into the engine-provided output buffer.
pub(crate) struct IdentityKernel;

impl Kernel for IdentityKernel {
    fn name(&self) -> &'static str {
        "cpu-identity"
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        if let Some((name, _)) = context.attributes.iter().next() {
            return Err(Error::Operator(format!(
                "Identity does not accept attribute '{name}'"
            )));
        }
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(Error::Operator(format!(
                "Identity expects 1 input and 1 output, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype() != output.dtype() {
            return Err(Error::UnsupportedDataType(format!(
                "Identity dtype mismatch: {} -> {}",
                input.dtype(),
                output.dtype()
            )));
        }
        if input.shape() != output.shape() {
            return Err(Error::InvalidShape(format!(
                "Identity shape mismatch: {} -> {}",
                input.shape(),
                output.shape()
            )));
        }
        output.copy_from(input)
    }
}
