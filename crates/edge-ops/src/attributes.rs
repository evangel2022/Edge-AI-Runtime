// SPDX-License-Identifier: Apache-2.0
use edge_core::{Error, Result};
use std::collections::BTreeMap;

/// Value of a graph-node attribute. P0 only needs scalar integer and float
/// attributes; the wider variants keep the IR representation explicit.
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeValue {
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 binary32 scalar.
    Float(f32),
    /// List of signed 64-bit integers.
    Ints(Vec<i64>),
    /// List of f32 scalars.
    Floats(Vec<f32>),
}

impl AttributeValue {
    /// Borrow an integer value when this attribute has that type.
    pub fn as_int(&self) -> Result<i64> {
        match self {
            AttributeValue::Int(value) => Ok(*value),
            _ => Err(Error::Operator("expected an integer attribute".into())),
        }
    }

    /// Borrow an f32 value when this attribute has scalar float type.
    pub fn as_float(&self) -> Result<f32> {
        match self {
            AttributeValue::Float(value) => Ok(*value),
            _ => Err(Error::Operator("expected a float attribute".into())),
        }
    }

    /// Borrow an integer list when this attribute has INTS type.
    pub fn as_ints(&self) -> Result<&[i64]> {
        match self {
            AttributeValue::Ints(values) => Ok(values),
            _ => Err(Error::Operator("expected an integer-list attribute".into())),
        }
    }

    /// Type name for diagnostics.
    pub fn type_name(&self) -> &'static str {
        match self {
            AttributeValue::Int(_) => "int",
            AttributeValue::Float(_) => "float",
            AttributeValue::Ints(_) => "ints",
            AttributeValue::Floats(_) => "floats",
        }
    }
}

/// Deterministically ordered node attributes.
pub type Attributes = BTreeMap<String, AttributeValue>;

/// Attribute types accepted by an operator definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttributeKind {
    /// Scalar integer (`AttributeValue::Int`).
    Int,
    /// Scalar float (`AttributeValue::Float`).
    Float,
    /// Integer list (`AttributeValue::Ints`).
    Ints,
    /// Float list (`AttributeValue::Floats`).
    Floats,
}

impl AttributeKind {
    pub(crate) fn accepts(self, value: &AttributeValue) -> bool {
        matches!(
            (self, value),
            (AttributeKind::Int, AttributeValue::Int(_))
                | (AttributeKind::Float, AttributeValue::Float(_))
                | (AttributeKind::Ints, AttributeValue::Ints(_))
                | (AttributeKind::Floats, AttributeValue::Floats(_))
        )
    }
}

/// Declaration of an attribute accepted or required by an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttributeSpec {
    /// Attribute name as it appears in the graph and ONNX model.
    pub name: &'static str,
    /// Required attribute value type.
    pub kind: AttributeKind,
    /// Whether the attribute must be present.
    pub required: bool,
}
