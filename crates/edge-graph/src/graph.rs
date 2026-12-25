// SPDX-License-Identifier: Apache-2.0
use crate::ids::{NodeId, ValueId};
use crate::node::{Edge, Node};
use crate::value::{Value, ValueKind};
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_ops::{Attributes, OperatorRegistry, TensorInfo};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet};

/// A validated-or-validatable SSA computation graph.
///
/// Nodes and values are appended in creation order. Validation resolves every
/// intermediate value's type and shape, verifies operator arity/attributes, and
/// returns a deterministic topological order.
#[derive(Debug, Clone)]
pub struct Graph {
    name: String,
    values: Vec<Value>,
    nodes: Vec<Node>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    resolved: bool,
}

impl Graph {
    /// Start an empty named graph.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            values: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            resolved: false,
        }
    }

    /// Graph name used in diagnostics and profiles.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// True after a successful `validate` call with no subsequent mutation.
    pub fn is_resolved(&self) -> bool {
        self.resolved
    }

    /// All values in dense creation order.
    pub fn values(&self) -> &[Value] {
        &self.values
    }

    /// All nodes in creation order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Runtime graph inputs, in declaration order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Graph outputs, in declaration order.
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Fetch a value by dense ID.
    pub fn value(&self, id: ValueId) -> Result<&Value> {
        self.values.get(id.0).ok_or_else(|| {
            Error::Graph(format!(
                "value {} is out of range (graph has {} values)",
                id.0,
                self.values.len()
            ))
        })
    }

    /// Fetch a value by its unique name.
    pub fn value_by_name(&self, name: &str) -> Option<&Value> {
        self.values.iter().find(|value| value.name == name)
    }

    /// Fetch a node by dense ID.
    pub fn node(&self, id: NodeId) -> Result<&Node> {
        self.nodes.get(id.0).ok_or_else(|| {
            Error::Graph(format!(
                "node {} is out of range (graph has {} nodes)",
                id.0,
                self.nodes.len()
            ))
        })
    }

    /// Add a typed runtime input.
    pub fn add_input(&mut self, name: &str, dtype: DType, shape: Shape) -> Result<ValueId> {
        let id = self.push_value(name, ValueKind::Input, Some(dtype), Some(shape))?;
        self.inputs.push(id);
        self.resolved = false;
        Ok(id)
    }

    /// Add a typed constant value. Its tensor storage is shared by execution plans.
    pub fn add_constant(&mut self, name: &str, tensor: Tensor) -> Result<ValueId> {
        let dtype = tensor.dtype();
        let shape = tensor.shape().clone();
        let id = self.push_value(name, ValueKind::Constant(tensor), Some(dtype), Some(shape))?;
        self.resolved = false;
        Ok(id)
    }

    /// Add a node and one untyped intermediate value per output name.
    ///
    /// Names are checked for uniqueness before the graph is modified. Output
    /// types and shapes are filled by `validate`.
    pub fn add_node(
        &mut self,
        op_type: &str,
        name: &str,
        inputs: &[ValueId],
        output_names: &[&str],
        attributes: Attributes,
    ) -> Result<Vec<ValueId>> {
        if op_type.is_empty() {
            return Err(Error::Graph("node operator name must not be empty".into()));
        }
        if name.is_empty() {
            return Err(Error::Graph("node name must not be empty".into()));
        }
        if self.nodes.iter().any(|node| node.name == name) {
            return Err(Error::Graph(format!("duplicate node name '{name}'")));
        }
        if output_names.is_empty() {
            return Err(Error::Graph(format!(
                "node '{name}' ({op_type}) must declare at least one output"
            )));
        }
        let mut stage = HashSet::new();
        for output in output_names {
            if output.is_empty() {
                return Err(Error::Graph(format!(
                    "node '{name}' has an empty output name"
                )));
            }
            if self.values.iter().any(|value| value.name == *output) || !stage.insert(*output) {
                return Err(Error::Graph(format!("duplicate value name '{output}'")));
            }
        }
        let node_id = NodeId(self.nodes.len());
        let mut outputs = Vec::with_capacity(output_names.len());
        for output in output_names {
            let id = ValueId(self.values.len());
            self.values.push(Value {
                id,
                name: (*output).to_string(),
                kind: ValueKind::Intermediate,
                dtype: None,
                shape: None,
            });
            outputs.push(id);
        }
        self.nodes.push(Node {
            id: node_id,
            name: name.to_string(),
            op_type: op_type.to_string(),
            inputs: inputs.to_vec(),
            outputs: outputs.clone(),
            attributes,
        });
        self.resolved = false;
        Ok(outputs)
    }

    /// Convenience wrapper for the common single-output node.
    pub fn add_node_single(
        &mut self,
        op_type: &str,
        name: &str,
        inputs: &[ValueId],
        output_name: &str,
        attributes: Attributes,
    ) -> Result<ValueId> {
        let outputs = self.add_node(op_type, name, inputs, &[output_name], attributes)?;
        Ok(outputs[0])
    }

    /// Declare a value as a graph output.
    pub fn mark_output(&mut self, value: ValueId) -> Result<()> {
        if value.0 >= self.values.len() {
            return Err(Error::Graph(format!(
                "cannot mark unknown value {} as an output",
                value.0
            )));
        }
        if self.outputs.contains(&value) {
            return Err(Error::Graph(format!(
                "value '{}' is already a graph output",
                self.values[value.0].name
            )));
        }
        self.outputs.push(value);
        self.resolved = false;
        Ok(())
    }

    /// All data dependencies in deterministic node/input order.
    pub fn edges(&self) -> Vec<Edge> {
        let mut edges = Vec::new();
        for node in &self.nodes {
            for (input_index, &from) in node.inputs.iter().enumerate() {
                edges.push(Edge {
                    from,
                    to: node.id,
                    input_index,
                });
            }
        }
        edges
    }

    /// Deterministic topological order for an already validated graph.
    ///
    /// Ties among ready nodes are resolved by ascending node ID, so repeated
    /// compilation produces the same execution plan.
    pub fn topological_order(&self) -> Result<Vec<NodeId>> {
        if !self.resolved {
            return Err(Error::Graph(
                "graph must be validated before requesting its execution order".into(),
            ));
        }
        let mut producer = vec![None; self.values.len()];
        for node in &self.nodes {
            for &output in &node.outputs {
                let slot = producer.get_mut(output.0).ok_or_else(|| {
                    Error::Graph(format!(
                        "node '{}' writes unknown value {}",
                        node.name, output.0
                    ))
                })?;
                *slot = Some(node.id);
            }
        }
        let mut indegree = vec![0usize; self.nodes.len()];
        let mut consumers: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        for node in &self.nodes {
            for &input in &node.inputs {
                if let Some(source) = producer.get(input.0).copied().flatten() {
                    indegree[node.id.0] += 1;
                    consumers[source.0].push(node.id);
                }
            }
        }
        let mut ready: BinaryHeap<Reverse<NodeId>> = BinaryHeap::new();
        for (index, &degree) in indegree.iter().enumerate() {
            if degree == 0 {
                ready.push(Reverse(NodeId(index)));
            }
        }
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(Reverse(node_id)) = ready.pop() {
            order.push(node_id);
            for &consumer in &consumers[node_id.0] {
                indegree[consumer.0] -= 1;
                if indegree[consumer.0] == 0 {
                    ready.push(Reverse(consumer));
                }
            }
        }
        if order.len() != self.nodes.len() {
            return Err(Error::Graph(
                "graph contains a cycle; topological order is undefined".into(),
            ));
        }
        Ok(order)
    }

    /// Validate the graph, resolve all types/shapes, and return topological order.
    ///
    /// Validation is transactional with respect to intermediate metadata: if it
    /// fails, intermediate types/shapes are cleared and the graph can be fixed
    /// and validated again.
    pub fn validate(&mut self, operators: &OperatorRegistry) -> Result<Vec<NodeId>> {
        self.resolved = false;
        self.clear_intermediate_types();
        match self.validate_inner(operators) {
            Ok(order) => {
                self.resolved = true;
                Ok(order)
            }
            Err(error) => {
                self.clear_intermediate_types();
                Err(error)
            }
        }
    }

    fn clear_intermediate_types(&mut self) {
        for value in &mut self.values {
            if matches!(value.kind, ValueKind::Intermediate) {
                value.dtype = None;
                value.shape = None;
            }
        }
    }

    fn validate_inner(&mut self, operators: &OperatorRegistry) -> Result<Vec<NodeId>> {
        let mut names = HashSet::with_capacity(self.values.len());
        for value in &self.values {
            if value.name.is_empty() {
                return Err(Error::Graph("value names must not be empty".into()));
            }
            if !names.insert(value.name.as_str()) {
                return Err(Error::Graph(format!(
                    "duplicate value name '{}'",
                    value.name
                )));
            }
        }

        let mut node_names = HashSet::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if node.name.is_empty() {
                return Err(Error::Graph("node names must not be empty".into()));
            }
            if !node_names.insert(node.name.as_str()) {
                return Err(Error::Graph(format!("duplicate node name '{}'", node.name)));
            }
        }

        let mut producer: Vec<Option<NodeId>> = vec![None; self.values.len()];
        for node in &self.nodes {
            for &output in &node.outputs {
                let Some(value) = self.values.get_mut(output.0) else {
                    return Err(Error::Graph(format!(
                        "node '{}' writes unknown value {}",
                        node.name, output.0
                    )));
                };
                if !matches!(value.kind, ValueKind::Intermediate) {
                    return Err(Error::Graph(format!(
                        "node '{}' cannot write {} value '{}'",
                        node.name,
                        value.kind.label(),
                        value.name
                    )));
                }
                if producer[output.0].is_some() {
                    return Err(Error::Graph(format!(
                        "value '{}' has more than one producer",
                        value.name
                    )));
                }
                producer[output.0] = Some(node.id);
            }
            for &input in &node.inputs {
                if input.0 >= self.values.len() {
                    return Err(Error::Graph(format!(
                        "node '{}' reads unknown value {}",
                        node.name, input.0
                    )));
                }
            }
        }
        for (index, value) in self.values.iter().enumerate() {
            if matches!(value.kind, ValueKind::Intermediate) && producer[index].is_none() {
                return Err(Error::Graph(format!(
                    "value '{}' is neither a graph input, a constant, nor produced by a node",
                    value.name
                )));
            }
            if matches!(value.kind, ValueKind::Input) && !self.inputs.contains(&value.id) {
                return Err(Error::Graph(format!(
                    "input value '{}' is missing from the graph input list",
                    value.name
                )));
            }
        }

        let mut indegree = vec![0usize; self.nodes.len()];
        let mut consumers: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        for node in &self.nodes {
            for &input in &node.inputs {
                if let Some(source) = producer[input.0] {
                    indegree[node.id.0] = indegree[node.id.0]
                        .checked_add(1)
                        .ok_or_else(|| Error::Graph("node input count overflow".into()))?;
                    consumers[source.0].push(node.id);
                }
            }
        }

        let mut ready: BinaryHeap<Reverse<NodeId>> = BinaryHeap::new();
        for (index, &degree) in indegree.iter().enumerate() {
            if degree == 0 {
                ready.push(Reverse(NodeId(index)));
            }
        }
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(Reverse(node_id)) = ready.pop() {
            order.push(node_id);
            for &consumer in &consumers[node_id.0] {
                indegree[consumer.0] -= 1;
                if indegree[consumer.0] == 0 {
                    ready.push(Reverse(consumer));
                }
            }
        }
        if order.len() != self.nodes.len() {
            let cyclic: Vec<String> = indegree
                .iter()
                .enumerate()
                .filter(|(_, degree)| **degree > 0)
                .map(|(index, _)| format!("'{}'", self.nodes[index].name))
                .collect();
            return Err(Error::Graph(format!(
                "graph contains a cycle involving node(s): {}",
                cyclic.join(", ")
            )));
        }

        for &node_id in &order {
            let (node_name, op_type, input_ids, output_ids, attributes) = {
                let node = &self.nodes[node_id.0];
                (
                    node.name.clone(),
                    node.op_type.clone(),
                    node.inputs.clone(),
                    node.outputs.clone(),
                    node.attributes.clone(),
                )
            };
            let definition = operators.get(&op_type).ok_or_else(|| {
                Error::Graph(format!(
                    "node '{node_name}' uses unsupported operator '{op_type}'"
                ))
            })?;
            let inputs = input_ids
                .iter()
                .map(|&id| {
                    self.value_info(id).ok_or_else(|| {
                        Error::Graph(format!(
                            "node '{node_name}' reads value {} before its type is known",
                            id.0
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let outputs = definition.infer(&inputs, &attributes).map_err(|error| {
                Error::Graph(format!(
                    "node '{}' ({}) is invalid: {error}",
                    node_name, op_type
                ))
            })?;
            if outputs.len() != output_ids.len() {
                return Err(Error::Graph(format!(
                    "node '{}' declares {} outputs, operator '{}' produces {}",
                    node_name,
                    output_ids.len(),
                    definition.name,
                    outputs.len()
                )));
            }
            for (output_id, info) in output_ids.iter().zip(outputs) {
                let value = &mut self.values[output_id.0];
                value.dtype = Some(info.dtype);
                value.shape = Some(info.shape);
            }
        }

        if self.outputs.is_empty() {
            return Err(Error::Graph(
                "graph must declare at least one output".into(),
            ));
        }
        for &output in &self.outputs {
            if output.0 >= self.values.len() || self.value_info(output).is_none() {
                return Err(Error::Graph(format!(
                    "graph output {output} has no resolved type and shape"
                )));
            }
        }
        Ok(order)
    }

    fn value_info(&self, id: ValueId) -> Option<TensorInfo> {
        let value = self.values.get(id.0)?;
        Some(TensorInfo {
            dtype: value.dtype?,
            shape: value.shape.clone()?,
        })
    }

    fn push_value(
        &mut self,
        name: &str,
        kind: ValueKind,
        dtype: Option<DType>,
        shape: Option<Shape>,
    ) -> Result<ValueId> {
        if name.is_empty() {
            return Err(Error::Graph("value names must not be empty".into()));
        }
        if self.values.iter().any(|value| value.name == name) {
            return Err(Error::Graph(format!("duplicate value name '{name}'")));
        }
        let id = ValueId(self.values.len());
        self.values.push(Value {
            id,
            name: name.to_string(),
            kind,
            dtype,
            shape,
        });
        Ok(id)
    }

    /// Map of value names to IDs for callers that need stable name lookups.
    pub fn value_ids_by_name(&self) -> BTreeMap<&str, ValueId> {
        self.values
            .iter()
            .map(|value| (value.name.as_str(), value.id))
            .collect()
    }
}
