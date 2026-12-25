// SPDX-License-Identifier: Apache-2.0
use crate::proto::{attributes_from_raw, parse_model, RawAttribute, RawGraph, RawModel, RawNode};
use crate::tensor::ParsedTensor;
use crate::{
    OnnxLimits, MAX_IR_VERSION, MAX_OPSET_VERSION, MIN_IR_VERSION, MIN_OPSET_VERSION,
    SUPPORTED_OPERATORS,
};
use edge_core::{Error, Result};
use edge_graph::Graph;
use edge_ops::{AttributeValue, Attributes, OperatorRegistry};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

/// Imported ONNX graph plus the version metadata that governed its conversion.
#[derive(Debug, Clone)]
pub struct OnnxModel {
    graph: Graph,
    ir_version: i64,
    opset_version: i64,
    producer_name: String,
    producer_version: String,
    model_version: i64,
}

impl OnnxModel {
    /// Validated graph with resolved value types and shapes.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Consume the imported wrapper and return the graph.
    pub fn into_graph(self) -> Graph {
        self.graph
    }

    /// ONNX IR version.
    pub fn ir_version(&self) -> i64 {
        self.ir_version
    }

    /// Default-domain ONNX opset version.
    pub fn opset_version(&self) -> i64 {
        self.opset_version
    }

    /// Producer name recorded in the model.
    pub fn producer_name(&self) -> &str {
        &self.producer_name
    }

    /// Producer version recorded in the model.
    pub fn producer_version(&self) -> &str {
        &self.producer_version
    }

    /// User model version recorded in the model.
    pub fn model_version(&self) -> i64 {
        self.model_version
    }
}

/// Import a supported ONNX model from an in-memory byte buffer.
pub fn import_onnx_bytes(bytes: &[u8], limits: &OnnxLimits) -> Result<OnnxModel> {
    if bytes.len() > limits.max_model_bytes {
        return Err(Error::Format(format!(
            "ONNX model is {} bytes, exceeding max_model_bytes {}",
            bytes.len(),
            limits.max_model_bytes
        )));
    }
    let raw = parse_model(bytes, limits)?;
    convert_model(raw, limits)
}

/// Import a supported ONNX model from a file.
pub fn import_onnx_file(path: impl AsRef<Path>, limits: &OnnxLimits) -> Result<OnnxModel> {
    let path = path.as_ref();
    let display = path.display().to_string();
    let metadata = fs::metadata(path).map_err(|error| Error::io(&display, error))?;
    let length = usize::try_from(metadata.len()).map_err(|_| {
        Error::Format(format!(
            "model '{display}' is too large to address on this platform"
        ))
    })?;
    if length > limits.max_model_bytes {
        return Err(Error::Format(format!(
            "model '{display}' is {length} bytes, exceeding max_model_bytes {}",
            limits.max_model_bytes
        )));
    }
    let bytes = fs::read(path).map_err(|error| Error::io(&display, error))?;
    import_onnx_bytes(&bytes, limits)
}

fn convert_model(model: RawModel, limits: &OnnxLimits) -> Result<OnnxModel> {
    let RawModel {
        ir_version,
        opset_imports,
        producer_name,
        producer_version,
        model_version,
        graph,
        has_functions,
        has_training_info,
    } = model;
    if has_functions {
        return Err(Error::Format(
            "ONNX local functions (ModelProto.functions) are not supported by P0".into(),
        ));
    }
    if has_training_info {
        return Err(Error::Format(
            "ONNX training_info is not supported by the inference-only P0 reader".into(),
        ));
    }
    let ir_version = ir_version
        .ok_or_else(|| Error::Format("ONNX model is missing required ir_version".into()))?;
    if !(MIN_IR_VERSION..=MAX_IR_VERSION).contains(&ir_version) {
        return Err(Error::Format(format!(
            "unsupported ONNX IR version {ir_version}; supported IR range is {MIN_IR_VERSION}..={MAX_IR_VERSION}"
        )));
    }

    let mut default_opsets = Vec::new();
    for (domain, version) in &opset_imports {
        if domain.is_empty() || domain == "ai.onnx" {
            default_opsets.push(*version);
        } else {
            return Err(Error::Format(format!(
                "unsupported ONNX opset domain '{domain}' (version {version}); only the default ai.onnx domain is supported"
            )));
        }
    }
    if default_opsets.len() != 1 {
        return Err(Error::Format(format!(
            "ONNX model must declare exactly one default ai.onnx opset import, found {}",
            default_opsets.len()
        )));
    }
    let opset_version = default_opsets[0];
    if !(MIN_OPSET_VERSION..=MAX_OPSET_VERSION).contains(&opset_version) {
        return Err(Error::Format(format!(
            "unsupported default ONNX opset {opset_version}; supported range is {MIN_OPSET_VERSION}..={MAX_OPSET_VERSION}"
        )));
    }

    let raw_graph =
        graph.ok_or_else(|| Error::Format("ONNX model is missing required graph".into()))?;
    let graph = convert_graph(raw_graph, limits)?;
    Ok(OnnxModel {
        graph,
        ir_version,
        opset_version,
        producer_name,
        producer_version,
        model_version,
    })
}

fn convert_graph(raw: RawGraph, limits: &OnnxLimits) -> Result<Graph> {
    let RawGraph {
        name,
        nodes,
        initializers,
        inputs,
        outputs,
    } = raw;
    let declared_value_count = nodes.iter().try_fold(
        initializers.len() + inputs.len() + outputs.len(),
        |total, node| {
            total
                .checked_add(node.outputs.len())
                .ok_or_else(|| Error::Format("ONNX graph value count overflow".into()))
        },
    )?;
    if declared_value_count > limits.max_values {
        return Err(Error::Format(format!(
            "ONNX graph declares {declared_value_count} values, exceeding max_values {}",
            limits.max_values
        )));
    }

    let graph_name = if name.is_empty() {
        "onnx_graph".to_string()
    } else {
        name
    };
    let mut graph = Graph::new(graph_name);

    let mut initializer_names = HashSet::new();
    for tensor in &initializers {
        if tensor.name.is_empty() {
            return Err(Error::Format("ONNX initializer has an empty name".into()));
        }
        if !initializer_names.insert(tensor.name.as_str()) {
            return Err(Error::Format(format!(
                "duplicate ONNX initializer '{}'",
                tensor.name
            )));
        }
    }

    let mut input_names = HashSet::new();
    for info in &inputs {
        if info.name.is_empty() {
            return Err(Error::Format("ONNX graph input has an empty name".into()));
        }
        if !input_names.insert(info.name.as_str()) {
            return Err(Error::Format(format!(
                "duplicate ONNX graph input '{}'",
                info.name
            )));
        }
    }

    for tensor in &initializers {
        if let Some(info) = inputs.iter().find(|info| info.name == tensor.name) {
            // ONNX models produced before IR v4 sometimes list initializers as
            // graph inputs as well. They remain constants (no override is
            // supported), but declared metadata must agree.
            if info.dtype != tensor.dtype || info.shape != tensor.shape {
                return Err(Error::Format(format!(
                    "initializer '{}' is {} {:?}, but graph input '{}' declares {} {:?}",
                    tensor.name, tensor.dtype, tensor.shape, info.name, info.dtype, info.shape
                )));
            }
        }
        graph
            .add_constant(&tensor.name, tensor.data.clone())
            .map_err(|error| {
                Error::Format(format!("ONNX initializer '{}': {error}", tensor.name))
            })?;
    }

    for info in &inputs {
        if initializer_names.contains(info.name.as_str()) {
            continue;
        }
        graph
            .add_input(&info.name, info.dtype, info.shape.clone())
            .map_err(|error| Error::Format(format!("ONNX graph input '{}': {error}", info.name)))?;
    }

    let mut node_names = HashSet::new();
    for (node_index, raw_node) in nodes.into_iter().enumerate() {
        let RawNode {
            name,
            op_type,
            domain,
            inputs,
            outputs,
            attributes,
        } = raw_node;
        if op_type.is_empty() {
            return Err(Error::Format(format!(
                "ONNX node at index {node_index} has an empty op_type"
            )));
        }
        if !(domain.is_empty() || domain == "ai.onnx") {
            return Err(Error::Format(format!(
                "unsupported ONNX node domain '{domain}' on node '{}' ({op_type}); only the default ai.onnx domain is supported",
                if name.is_empty() { "<unnamed>" } else { &name }
            )));
        }
        let name = if name.is_empty() {
            let mut candidate =
                format!("__onnx_{}_node_{node_index}", op_type.to_ascii_lowercase());
            let mut suffix = 0usize;
            while node_names.contains(&candidate) {
                suffix += 1;
                candidate = format!(
                    "__onnx_{}_node_{node_index}_{suffix}",
                    op_type.to_ascii_lowercase()
                );
            }
            candidate
        } else {
            name
        };
        if !node_names.insert(name.clone()) {
            return Err(Error::Format(format!("duplicate ONNX node name '{name}'")));
        }
        if inputs.iter().any(String::is_empty) {
            return Err(Error::Format(format!(
                "ONNX node '{name}' has an empty optional input; optional inputs are unsupported"
            )));
        }
        if outputs.is_empty() {
            return Err(Error::Format(format!(
                "ONNX node '{name}' ({op_type}) has no outputs"
            )));
        }
        if outputs.iter().any(String::is_empty) {
            return Err(Error::Format(format!(
                "ONNX node '{name}' ({op_type}) has an empty optional output; optional outputs are unsupported"
            )));
        }

        if op_type == "Constant" {
            if !inputs.is_empty() {
                return Err(Error::Format(format!(
                    "ONNX Constant node '{name}' must not have inputs"
                )));
            }
            if outputs.len() != 1 {
                return Err(Error::Format(format!(
                    "ONNX Constant node '{name}' must have exactly one output, got {}",
                    outputs.len()
                )));
            }
            let tensor = constant_tensor_from_attributes(&attributes, &name, limits)?;
            graph
                .add_constant(&outputs[0], tensor.data)
                .map_err(|error| {
                    Error::Format(format!(
                        "ONNX Constant node '{name}' output '{}': {error}",
                        outputs[0]
                    ))
                })?;
            continue;
        }
        if !SUPPORTED_OPERATORS.contains(&op_type.as_str()) {
            return Err(Error::Format(format!(
                "unsupported ONNX operator '{op_type}' at node '{name}'; supported operators: {}",
                SUPPORTED_OPERATORS.join(", ")
            )));
        }
        let canonical_op = if op_type == "Relu" {
            "ReLU"
        } else {
            op_type.as_str()
        };
        let context = format!("ONNX node '{name}' ({op_type})");
        let mut attributes: Attributes = attributes_from_raw(&attributes, &context)?;
        let mut data_inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        match op_type.as_str() {
            "Reshape" => {
                if inputs.len() != 2 {
                    return Err(Error::Format(format!(
                        "{context}: Reshape expects data and a constant shape input"
                    )));
                }
                if let Some(allowzero) = attributes.remove("allowzero") {
                    match allowzero {
                        AttributeValue::Int(0) => {}
                        AttributeValue::Int(value) => {
                            return Err(Error::Format(format!(
                                "{context}: Reshape allowzero={value} is not supported in P1"
                            )))
                        }
                        _ => {
                            return Err(Error::Format(format!(
                                "{context}: Reshape allowzero must be an integer"
                            )))
                        }
                    }
                }
                if let Some(unknown) = attributes.keys().next() {
                    return Err(Error::Format(format!(
                        "{context}: Reshape attribute '{unknown}' is not supported in P1"
                    )));
                }
                let shape = constant_i64_vector(&graph, &inputs[1], &context)?;
                attributes.insert("shape".into(), AttributeValue::Ints(shape));
                data_inputs.truncate(1);
            }
            "ReduceMean" => {
                if inputs.is_empty() || inputs.len() > 2 {
                    return Err(Error::Format(format!(
                        "{context}: ReduceMean expects one data input and optional constant axes"
                    )));
                }
                if let Some(noop) = attributes.remove("noop_with_empty_axes") {
                    match noop {
                        AttributeValue::Int(0) => {}
                        AttributeValue::Int(value) => {
                            return Err(Error::Format(format!(
                                "{context}: ReduceMean noop_with_empty_axes={value} is not supported in P1"
                            )))
                        }
                        _ => {
                            return Err(Error::Format(format!(
                                "{context}: ReduceMean noop_with_empty_axes must be an integer"
                            )))
                        }
                    }
                }
                if inputs.len() == 2 {
                    if attributes.contains_key("axes") {
                        return Err(Error::Format(format!(
                            "{context}: ReduceMean specifies axes both as attribute and input"
                        )));
                    }
                    let axes = constant_i64_vector(&graph, &inputs[1], &context)?;
                    attributes.insert("axes".into(), AttributeValue::Ints(axes));
                }
                for name in attributes.keys() {
                    if name != "axes" && name != "keepdims" {
                        return Err(Error::Format(format!(
                            "{context}: ReduceMean attribute '{name}' is not supported in P1"
                        )));
                    }
                }
                data_inputs.truncate(1);
            }
            _ => {}
        }
        let mut input_ids = Vec::with_capacity(data_inputs.len());
        for input in &data_inputs {
            let value = graph.value_by_name(input).ok_or_else(|| {
                Error::Format(format!("{context} references unknown value '{input}'"))
            })?;
            input_ids.push(value.id());
        }
        let output_refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
        graph
            .add_node(canonical_op, &name, &input_ids, &output_refs, attributes)
            .map_err(|error| Error::Format(format!("{context}: {error}")))?;
        if graph.values().len() > limits.max_values {
            return Err(Error::Format(format!(
                "ONNX graph values exceed max_values {}",
                limits.max_values
            )));
        }
    }

    if outputs.is_empty() {
        return Err(Error::Format(
            "ONNX graph must declare at least one output".into(),
        ));
    }
    let mut output_names = HashSet::new();
    for info in &outputs {
        if info.name.is_empty() {
            return Err(Error::Format("ONNX graph output has an empty name".into()));
        }
        if !output_names.insert(info.name.as_str()) {
            return Err(Error::Format(format!(
                "duplicate ONNX graph output '{}'",
                info.name
            )));
        }
        let value = graph.value_by_name(&info.name).ok_or_else(|| {
            Error::Format(format!(
                "ONNX graph output '{}' is not an input, initializer, Constant or node output",
                info.name
            ))
        })?;
        let value_id = value.id();
        graph.mark_output(value_id).map_err(|error| {
            Error::Format(format!("ONNX graph output '{}': {error}", info.name))
        })?;
    }
    if graph.values().len() > limits.max_values {
        return Err(Error::Format(format!(
            "ONNX graph has {} values, exceeding max_values {}",
            graph.values().len(),
            limits.max_values
        )));
    }

    // Validation uses the same built-in operator definitions as native graphs.
    // That keeps one source of truth for arity, attributes, dtype and shape rules.
    let operators = OperatorRegistry::with_builtins();
    graph
        .validate(&operators)
        .map_err(|error| Error::Format(format!("ONNX graph validation failed: {error}")))?;

    for info in &outputs {
        let value = graph.value_by_name(&info.name).ok_or_else(|| {
            Error::Format(format!(
                "ONNX graph output '{}' disappeared during validation",
                info.name
            ))
        })?;
        if value.dtype() != Some(info.dtype) {
            return Err(Error::Format(format!(
                "ONNX output '{}' declares dtype {}, but shape inference produced {}",
                info.name,
                info.dtype,
                value
                    .dtype()
                    .map(|dtype| dtype.to_string())
                    .unwrap_or_else(|| "<unknown>".into())
            )));
        }
        if value.shape() != Some(&info.shape) {
            return Err(Error::Format(format!(
                "ONNX output '{}' declares shape {}, but shape inference produced {}",
                info.name,
                info.shape,
                value
                    .shape()
                    .map(|shape| shape.to_string())
                    .unwrap_or_else(|| "<unknown>".into())
            )));
        }
    }
    Ok(graph)
}

fn constant_i64_vector(graph: &Graph, name: &str, context: &str) -> Result<Vec<i64>> {
    let value = graph
        .value_by_name(name)
        .ok_or_else(|| Error::Format(format!("{context}: unknown constant input '{name}'")))?;
    let tensor = value.constant().ok_or_else(|| {
        Error::Format(format!(
            "{context}: input '{name}' must be a constant INT64 tensor; dynamic shape/axes inputs are not supported in P1"
        ))
    })?;
    if tensor.dtype() != edge_core::DType::I64 || tensor.rank() != 1 {
        return Err(Error::Format(format!(
            "{context}: input '{name}' must be a rank-1 INT64 constant, got {} {:?}",
            tensor.dtype(),
            tensor.shape()
        )));
    }
    Ok(tensor.as_i64()?.to_vec())
}

fn constant_tensor_from_attributes(
    raw_attributes: &[RawAttribute],
    node_name: &str,
    limits: &OnnxLimits,
) -> Result<ParsedTensor> {
    let context = format!("ONNX Constant node '{node_name}'");
    let mut tensors = Vec::new();
    for attribute in raw_attributes {
        let kind = attribute.effective_kind().ok_or_else(|| {
            Error::Format(format!(
                "{context}: attribute '{}' has no ONNX attribute type",
                attribute.name
            ))
        })?;
        let valid = match attribute.name.as_str() {
            "value" => kind == 4,
            "value_float" => kind == 1,
            "value_int" => kind == 2,
            "value_floats" => kind == 6,
            "value_ints" => kind == 7,
            other => {
                return Err(Error::Format(format!(
                    "{context}: Constant attribute '{other}' is not supported by P0 \
                     (supported: value, value_float, value_int, value_floats, value_ints)"
                )));
            }
        };
        if !valid {
            return Err(Error::Format(format!(
                "{context}: Constant attribute '{}' has the wrong ONNX attribute type {kind}",
                attribute.name
            )));
        }
        let tensor = attribute.to_tensor(&context)?;
        if tensor.data.byte_len() > limits.max_tensor_bytes {
            return Err(Error::Format(format!(
                "{context}: tensor is {} bytes, exceeding max_tensor_bytes {}",
                tensor.data.byte_len(),
                limits.max_tensor_bytes
            )));
        }
        tensors.push(tensor);
    }
    if tensors.len() != 1 {
        return Err(Error::Format(format!(
            "{context}: exactly one value attribute is required, found {}",
            tensors.len()
        )));
    }
    Ok(tensors.remove(0))
}
