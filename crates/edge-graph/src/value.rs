// SPDX-License-Identifier: Apache-2.0
use crate::ids::ValueId;
use edge_core::{DType, Shape, Tensor};

/// Origin of a graph value.
#[derive(Debug, Clone)]
pub enum ValueKind {
    /// Supplied by the caller at run time.
    Input,
    /// Stored in the model; shared across runs without copying.
    Constant(Tensor),
    /// Produced by exactly one node.
    Intermediate,
}

impl ValueKind {
    /// Human-readable origin label.
    pub fn label(&self) -> &'static str {
        match self {
            ValueKind::Input => "input",
            ValueKind::Constant(_) => "constant",
            ValueKind::Intermediate => "value",
        }
    }
}

/// A named SSA value in the graph. Type and shape are `None` until validation
/// for intermediate values; inputs and constants are typed at construction.
#[derive(Debug, Clone)]
pub struct Value {
    pub(crate) id: ValueId,
    pub(crate) name: String,
    pub(crate) kind: ValueKind,
    pub(crate) dtype: Option<DType>,
    pub(crate) shape: Option<Shape>,
}

impl Value {
    /// Dense index in the owning graph.
    pub fn id(&self) -> ValueId {
        self.id
    }

    /// Unique, non-empty value name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Origin of this value.
    pub fn kind(&self) -> &ValueKind {
        &self.kind
    }

    /// Resolved element type, or `None` for an unvalidated intermediate.
    pub fn dtype(&self) -> Option<DType> {
        self.dtype
    }

    /// Resolved shape, or `None` for an unvalidated intermediate.
    pub fn shape(&self) -> Option<&Shape> {
        self.shape.as_ref()
    }

    /// Constant tensor payload, if this value is a constant.
    pub fn constant(&self) -> Option<&Tensor> {
        match &self.kind {
            ValueKind::Constant(tensor) => Some(tensor),
            _ => None,
        }
    }
}
