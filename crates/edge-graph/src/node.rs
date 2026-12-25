// SPDX-License-Identifier: Apache-2.0
use crate::ids::{NodeId, ValueId};
use edge_ops::{AttributeValue, Attributes};

/// A graph operation with ordered inputs, ordered outputs and attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub(crate) id: NodeId,
    pub(crate) name: String,
    pub(crate) op_type: String,
    pub(crate) inputs: Vec<ValueId>,
    pub(crate) outputs: Vec<ValueId>,
    pub(crate) attributes: Attributes,
}

impl Node {
    /// Stable index in the owning graph.
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// Unique, non-empty node name used in diagnostics and profiles.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Canonical operator name.
    pub fn op_type(&self) -> &str {
        &self.op_type
    }

    /// Input values in operator-port order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Output values in operator-port order.
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Validated node attributes.
    pub fn attributes(&self) -> &Attributes {
        &self.attributes
    }

    /// Look up an integer attribute without copying the map.
    pub fn int_attribute(&self, name: &str) -> Option<i64> {
        match self.attributes.get(name) {
            Some(AttributeValue::Int(value)) => Some(*value),
            _ => None,
        }
    }
}

/// A directed data dependency from a value to one input port of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edge {
    /// Producing/input/constant value.
    pub from: ValueId,
    /// Consuming node.
    pub to: NodeId,
    /// Index in the consuming node's input list.
    pub input_index: usize,
}
