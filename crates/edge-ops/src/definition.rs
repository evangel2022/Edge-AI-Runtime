// SPDX-License-Identifier: Apache-2.0
use crate::attributes::{AttributeSpec, Attributes};
use edge_core::{DType, Error, Result, Shape};

/// Tensor metadata used by shape inference. No storage is involved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Element type.
    pub dtype: DType,
    /// Static shape.
    pub shape: Shape,
}

/// A shape-inference function receives fully typed inputs and validated attributes.
pub type InferShapesFn = fn(&[TensorInfo], &Attributes) -> Result<Vec<TensorInfo>>;

#[derive(Debug, Clone, Copy)]
enum Arity {
    Fixed(usize),
    Variadic { min: usize, max: Option<usize> },
}

/// Description of one operator: arity, allowed attributes and shape rules.
#[derive(Debug, Clone)]
pub struct OperatorDefinition {
    /// Canonical operator name used by the graph IR.
    pub name: &'static str,
    /// Fixed number of inputs accepted by P0 operators.
    pub num_inputs: usize,
    /// Fixed number of outputs produced by P0 operators.
    pub num_outputs: usize,
    /// Attributes understood by the operator.
    pub attributes: &'static [AttributeSpec],
    arity: Arity,
    infer_shapes: InferShapesFn,
}

impl OperatorDefinition {
    /// Construct a definition. Kernel code is intentionally supplied elsewhere.
    pub const fn new(
        name: &'static str,
        num_inputs: usize,
        num_outputs: usize,
        attributes: &'static [AttributeSpec],
        infer_shapes: InferShapesFn,
    ) -> Self {
        Self {
            name,
            num_inputs,
            num_outputs,
            attributes,
            arity: Arity::Fixed(num_inputs),
            infer_shapes,
        }
    }

    /// Construct a variadic operator definition. `num_inputs` records the
    /// minimum accepted input count; `max_inputs=None` means unbounded.
    pub const fn new_variadic(
        name: &'static str,
        min_inputs: usize,
        max_inputs: Option<usize>,
        num_outputs: usize,
        attributes: &'static [AttributeSpec],
        infer_shapes: InferShapesFn,
    ) -> Self {
        Self {
            name,
            num_inputs: min_inputs,
            num_outputs,
            attributes,
            arity: Arity::Variadic {
                min: min_inputs,
                max: max_inputs,
            },
            infer_shapes,
        }
    }

    /// Reject unknown, missing or mistyped attributes.
    pub fn validate_attributes(&self, attributes: &Attributes) -> Result<()> {
        for (name, value) in attributes {
            let Some(spec) = self.attributes.iter().find(|spec| spec.name == name) else {
                return Err(Error::Operator(format!(
                    "{} does not accept attribute '{name}'",
                    self.name
                )));
            };
            if !spec.kind.accepts(value) {
                return Err(Error::Operator(format!(
                    "{} attribute '{name}' expects {}, got {}",
                    self.name,
                    attribute_kind_name(spec.kind),
                    value.type_name()
                )));
            }
        }
        for spec in self.attributes {
            if spec.required && !attributes.contains_key(spec.name) {
                return Err(Error::Operator(format!(
                    "{} requires attribute '{}'",
                    self.name, spec.name
                )));
            }
        }
        Ok(())
    }

    /// Validate attributes, arity and input/output types, then infer output metadata.
    pub fn infer(&self, inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
        let valid_arity = match self.arity {
            Arity::Fixed(expected) => inputs.len() == expected,
            Arity::Variadic { min, max } => {
                inputs.len() >= min && max.is_none_or(|maximum| inputs.len() <= maximum)
            }
        };
        if !valid_arity {
            let expected = match self.arity {
                Arity::Fixed(count) => format!("{count}"),
                Arity::Variadic { min, max: None } => format!("at least {min}"),
                Arity::Variadic {
                    min,
                    max: Some(max),
                } => format!("{min}..={max}"),
            };
            return Err(Error::Operator(format!(
                "{} expects {expected} input(s), got {}",
                self.name,
                inputs.len()
            )));
        }
        self.validate_attributes(attributes)?;
        let outputs = (self.infer_shapes)(inputs, attributes)?;
        if outputs.len() != self.num_outputs {
            return Err(Error::Internal(format!(
                "{} shape inference returned {} outputs, expected {}",
                self.name,
                outputs.len(),
                self.num_outputs
            )));
        }
        Ok(outputs)
    }
}

fn attribute_kind_name(kind: crate::attributes::AttributeKind) -> &'static str {
    match kind {
        crate::attributes::AttributeKind::Int => "int",
        crate::attributes::AttributeKind::Float => "float",
        crate::attributes::AttributeKind::Ints => "ints",
        crate::attributes::AttributeKind::Floats => "floats",
    }
}
