// SPDX-License-Identifier: Apache-2.0
use crate::tensor::{onnx_dtype, parse_tensor, ParsedTensor};
use crate::wire::{append_f32, append_varints, format_error, Reader};
use crate::OnnxLimits;
use edge_core::{DType, Error, Result, Shape};
use edge_ops::{AttributeValue, Attributes};

#[derive(Debug, Default)]
pub(crate) struct RawModel {
    pub(crate) ir_version: Option<i64>,
    pub(crate) opset_imports: Vec<(String, i64)>,
    pub(crate) producer_name: String,
    pub(crate) producer_version: String,
    pub(crate) model_version: i64,
    pub(crate) graph: Option<RawGraph>,
    pub(crate) has_functions: bool,
    pub(crate) has_training_info: bool,
}

#[derive(Debug, Default)]
pub(crate) struct RawGraph {
    pub(crate) name: String,
    pub(crate) nodes: Vec<RawNode>,
    pub(crate) initializers: Vec<ParsedTensor>,
    pub(crate) inputs: Vec<RawValueInfo>,
    pub(crate) outputs: Vec<RawValueInfo>,
}

#[derive(Debug)]
pub(crate) struct RawNode {
    pub(crate) name: String,
    pub(crate) op_type: String,
    pub(crate) domain: String,
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) attributes: Vec<RawAttribute>,
}

#[derive(Debug, Default)]
pub(crate) struct RawAttribute {
    pub(crate) name: String,
    pub(crate) kind: Option<i64>,
    pub(crate) f: f32,
    pub(crate) f_present: bool,
    pub(crate) i: i64,
    pub(crate) i_present: bool,
    pub(crate) floats: Vec<f32>,
    pub(crate) ints: Vec<i64>,
    pub(crate) tensor: Option<ParsedTensor>,
    pub(crate) ref_attr_name: Option<String>,
    pub(crate) has_string_payload: bool,
    pub(crate) has_graph_payload: bool,
    pub(crate) has_tensors_payload: bool,
    pub(crate) has_strings_payload: bool,
    pub(crate) has_type_proto_payload: bool,
}

#[derive(Debug)]
pub(crate) struct RawValueInfo {
    pub(crate) name: String,
    pub(crate) dtype: DType,
    pub(crate) shape: Shape,
}

pub(crate) fn parse_model(bytes: &[u8], limits: &OnnxLimits) -> Result<RawModel> {
    if bytes.len() > limits.max_model_bytes {
        return Err(Error::Format(format!(
            "ONNX model is {} bytes, exceeding max_model_bytes {}",
            bytes.len(),
            limits.max_model_bytes
        )));
    }
    let mut reader = Reader::new(bytes, 0);
    let mut model = RawModel::default();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => model.ir_version = Some(read_scalar_i64(&mut reader, wire, "ir_version")?),
            2 => model.producer_name = reader.read_string("producer_name")?,
            3 => model.producer_version = reader.read_string("producer_version")?,
            4 => {
                let _ = reader.read_string("model domain")?;
            }
            5 => model.model_version = read_scalar_i64(&mut reader, wire, "model_version")?,
            6 => {
                let _ = reader.read_string("model doc_string")?;
            }
            7 => {
                let mut graph_reader = reader.sub_reader("ModelProto.graph")?;
                if model.graph.is_some() {
                    return Err(Error::Format(
                        "ONNX model contains more than one graph".into(),
                    ));
                }
                model.graph = Some(parse_graph(&mut graph_reader, limits)?);
            }
            8 => {
                let mut opset_reader = reader.sub_reader("ModelProto.opset_import")?;
                model.opset_imports.push(parse_opset(&mut opset_reader)?);
            }
            14 | 26 => reader.skip(wire)?,
            20 => {
                model.has_training_info = true;
                reader.skip(wire)?;
            }
            25 => {
                model.has_functions = true;
                reader.skip(wire)?;
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(model)
}

fn parse_opset(reader: &mut Reader<'_>) -> Result<(String, i64)> {
    let mut domain = String::new();
    let mut version = 0i64;
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => domain = reader.read_string("opset domain")?,
            2 => version = read_scalar_i64(reader, wire, "opset version")?,
            _ => reader.skip(wire)?,
        }
    }
    if domain.is_empty() {
        domain = "ai.onnx".into();
    }
    Ok((domain, version))
}

fn parse_graph(reader: &mut Reader<'_>, limits: &OnnxLimits) -> Result<RawGraph> {
    let mut graph = RawGraph::default();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => {
                let mut node_reader = reader.sub_reader("GraphProto.node")?;
                if graph.nodes.len() >= limits.max_nodes {
                    return Err(Error::Format(format!(
                        "ONNX graph exceeds max_nodes {}",
                        limits.max_nodes
                    )));
                }
                graph.nodes.push(parse_node(&mut node_reader, limits)?);
            }
            2 => graph.name = reader.read_string("graph name")?,
            5 => {
                let field_offset = reader.offset();
                let mut tensor_reader = reader.sub_reader("GraphProto.initializer")?;
                let tensor = parse_tensor_from_reader(&mut tensor_reader, limits, field_offset)?;
                graph.initializers.push(tensor);
            }
            10 => {
                let _ = reader.read_string("graph doc_string")?;
            }
            11 => {
                let mut info_reader = reader.sub_reader("GraphProto.input")?;
                graph.inputs.push(parse_value_info(&mut info_reader)?);
            }
            12 => {
                let mut info_reader = reader.sub_reader("GraphProto.output")?;
                graph.outputs.push(parse_value_info(&mut info_reader)?);
            }
            13 | 16 => reader.skip(wire)?,
            14 => {
                return Err(Error::Format(
                    "ONNX graph quantization_annotation is not supported by P0".into(),
                ));
            }
            15 => {
                return Err(Error::Format(
                    "ONNX sparse initializers are not supported by P0".into(),
                ));
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(graph)
}

fn parse_node(reader: &mut Reader<'_>, limits: &OnnxLimits) -> Result<RawNode> {
    let mut name = String::new();
    let mut op_type = String::new();
    let mut domain = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attributes = Vec::new();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => inputs.push(reader.read_string("node input name")?),
            2 => outputs.push(reader.read_string("node output name")?),
            3 => name = reader.read_string("node name")?,
            4 => op_type = reader.read_string("node op_type")?,
            5 => {
                let field_offset = reader.offset();
                let mut attr_reader = reader.sub_reader("NodeProto.attribute")?;
                attributes.push(parse_attribute(&mut attr_reader, limits, field_offset)?);
            }
            6 => {
                let _ = reader.read_string("node doc_string")?;
            }
            7 => domain = reader.read_string("node domain")?,
            8 | 9 => reader.skip(wire)?,
            _ => reader.skip(wire)?,
        }
    }
    Ok(RawNode {
        name,
        op_type,
        domain,
        inputs,
        outputs,
        attributes,
    })
}

fn parse_attribute(
    reader: &mut Reader<'_>,
    limits: &OnnxLimits,
    tensor_base_offset: usize,
) -> Result<RawAttribute> {
    let mut attribute = RawAttribute::default();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => attribute.name = reader.read_string("attribute name")?,
            2 => {
                if wire != 5 {
                    return Err(format_error(
                        reader.offset(),
                        "attribute f must be a 32-bit fixed field",
                    ));
                }
                attribute.f = f32::from_bits(reader.read_fixed32()?);
                attribute.f_present = true;
            }
            3 => {
                attribute.i = read_scalar_i64(reader, wire, "attribute i")?;
                attribute.i_present = true;
            }
            4 => {
                let _ = reader.read_len_bytes("attribute s")?;
                attribute.has_string_payload = true;
            }
            5 => {
                let mut tensor_reader = reader.sub_reader("AttributeProto.t")?;
                attribute.tensor = Some(parse_tensor_from_reader(
                    &mut tensor_reader,
                    limits,
                    tensor_base_offset,
                )?);
            }
            6 => {
                let _ = reader.read_len_bytes("attribute g")?;
                attribute.has_graph_payload = true;
            }
            7 => append_f32(reader, wire, &mut attribute.floats)?,
            8 => append_varints(reader, wire, &mut attribute.ints)?,
            9 => {
                let _ = reader.read_len_bytes("attribute strings element")?;
                attribute.has_strings_payload = true;
            }
            10 => {
                let _ = reader.read_len_bytes("attribute tensors element")?;
                attribute.has_tensors_payload = true;
            }
            11 => {
                let _ = reader.read_len_bytes("attribute graphs element")?;
                attribute.has_graph_payload = true;
            }
            13 => {
                let _ = reader.read_string("attribute doc_string")?;
            }
            14 => {
                let _ = reader.read_len_bytes("attribute type_protos element")?;
                attribute.has_type_proto_payload = true;
            }
            20 => attribute.kind = Some(read_scalar_i64(reader, wire, "attribute type")?),
            21 => {
                attribute.ref_attr_name = Some(reader.read_string("attribute ref_attr_name")?);
            }
            22 => {
                let _ = reader.read_len_bytes("attribute sparse_tensors element")?;
                attribute.has_graph_payload = true;
            }
            _ => reader.skip(wire)?,
        }
    }
    if attribute.ref_attr_name.is_some() {
        return Err(Error::Format(format!(
            "attribute '{}' uses ref_attr_name (function attributes are not supported)",
            attribute.name
        )));
    }
    Ok(attribute)
}

fn parse_tensor_from_reader(
    reader: &mut Reader<'_>,
    limits: &OnnxLimits,
    base_offset: usize,
) -> Result<ParsedTensor> {
    // Reconstruct a contiguous reader view for the tensor submessage. The
    // submessage is already bounded by its length prefix, so reading to its end
    // cannot escape the parent.
    let mut bytes = Vec::new();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        bytes.extend_from_slice(&encode_key(field, wire));
        match wire {
            0 => bytes.extend_from_slice(&encode_varint(reader.read_varint()?)),
            1 => bytes.extend_from_slice(&reader.read_fixed64()?.to_le_bytes()),
            2 => {
                let data = reader.read_len_bytes("tensor submessage")?;
                bytes.extend_from_slice(&encode_varint(data.len() as u64));
                bytes.extend_from_slice(data);
            }
            5 => bytes.extend_from_slice(&reader.read_fixed32()?.to_le_bytes()),
            _ => {
                return Err(format_error(
                    reader.offset(),
                    "unsupported wire type inside tensor submessage",
                ));
            }
        }
    }
    parse_tensor(&bytes, base_offset, limits)
}

fn encode_key(field: u32, wire: u8) -> Vec<u8> {
    encode_varint((u64::from(field) << 3) | u64::from(wire))
}

fn encode_varint(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(10);
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        bytes.push(byte);
        if value == 0 {
            break;
        }
    }
    bytes
}

fn parse_value_info(reader: &mut Reader<'_>) -> Result<RawValueInfo> {
    let mut name: Option<String> = None;
    let mut type_reader: Option<Reader<'_>> = None;
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => name = Some(reader.read_string("value_info name")?),
            2 => type_reader = Some(reader.sub_reader("ValueInfoProto.type")?),
            3 => {
                let _ = reader.read_string("value_info doc_string")?;
            }
            _ => reader.skip(wire)?,
        }
    }
    let name = name.ok_or_else(|| Error::Format("ONNX ValueInfoProto has no name".into()))?;
    let type_reader = type_reader.ok_or_else(|| {
        Error::Format(format!(
            "ONNX value '{name}' has no tensor type; only static tensor inputs/outputs are supported"
        ))
    })?;
    let (dtype, shape) = parse_type(type_reader, &name)?;
    Ok(RawValueInfo { name, dtype, shape })
}

fn parse_type(mut reader: Reader<'_>, context: &str) -> Result<(DType, Shape)> {
    let mut tensor_type: Option<Reader<'_>> = None;
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => tensor_type = Some(reader.sub_reader("TypeProto.tensor_type")?),
            4 | 5 | 6 | 8 | 9 => {
                return Err(Error::Format(format!(
                    "ONNX value '{context}' is not a tensor type; sequence, map, optional, sparse and non-tensor types are unsupported"
                )));
            }
            _ => reader.skip(wire)?,
        }
    }
    let mut reader = tensor_type.ok_or_else(|| {
        Error::Format(format!(
            "ONNX value '{context}' has no tensor type; only tensors are supported"
        ))
    })?;
    let mut elem_type: Option<i64> = None;
    let mut shape_reader: Option<Reader<'_>> = None;
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => elem_type = Some(read_scalar_i64(&mut reader, wire, "elem_type")?),
            2 => shape_reader = Some(reader.sub_reader("TensorTypeProto.shape")?),
            _ => reader.skip(wire)?,
        }
    }
    let elem_type = elem_type
        .ok_or_else(|| Error::Format(format!("ONNX tensor '{context}' has no elem_type")))?;
    let dtype = onnx_dtype(elem_type, &format!("ONNX value '{context}'"))?;
    let shape_reader = shape_reader.ok_or_else(|| {
        Error::Format(format!(
            "ONNX tensor '{context}' has no shape; unknown-rank tensors are unsupported"
        ))
    })?;
    let dims = parse_tensor_shape(shape_reader, context)?;
    let shape = Shape::new(dims)
        .map_err(|error| Error::Format(format!("ONNX value '{context}': {error}")))?;
    Ok((dtype, shape))
}

fn parse_tensor_shape(mut reader: Reader<'_>, context: &str) -> Result<Vec<usize>> {
    let mut dims = Vec::new();
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => {
                let mut dim_reader = reader.sub_reader("TensorShapeProto.dim")?;
                dims.push(parse_dim(&mut dim_reader, context)?);
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(dims)
}

fn parse_dim(reader: &mut Reader<'_>, context: &str) -> Result<usize> {
    let mut value: Option<i64> = None;
    let mut parameter: Option<String> = None;
    while !reader.is_empty() {
        let (field, wire) = reader.read_key()?;
        match field {
            1 => value = Some(read_scalar_i64(reader, wire, "dim_value")?),
            2 => parameter = Some(reader.read_string("dim_param")?),
            3 => {
                let _ = reader.read_string("dim denotation")?;
            }
            _ => reader.skip(wire)?,
        }
    }
    if let Some(parameter) = parameter {
        return Err(Error::Format(format!(
            "ONNX value '{context}' has dynamic dimension '{parameter}'; P0 requires fully static shapes"
        )));
    }
    let value = value.ok_or_else(|| {
        Error::Format(format!(
            "ONNX value '{context}' has an unknown dimension; P0 requires fully static shapes"
        ))
    })?;
    usize::try_from(value).map_err(|_| {
        Error::Format(format!(
            "ONNX value '{context}' has invalid negative dimension {value}"
        ))
    })
}

fn read_scalar_i64(reader: &mut Reader<'_>, wire: u8, what: &str) -> Result<i64> {
    if wire != 0 {
        return Err(format_error(
            reader.offset(),
            format!("{what} must be encoded as a varint"),
        ));
    }
    Ok(reader.read_varint()? as i64)
}

impl RawAttribute {
    pub(crate) fn effective_kind(&self) -> Option<i64> {
        self.kind.or({
            if self.i_present {
                Some(2)
            } else if self.f_present {
                Some(1)
            } else if !self.floats.is_empty() {
                Some(6)
            } else if !self.ints.is_empty() {
                Some(7)
            } else {
                None
            }
        })
    }

    pub(crate) fn to_attribute_value(&self, context: &str) -> Result<AttributeValue> {
        if self.has_string_payload
            || self.has_graph_payload
            || self.has_tensors_payload
            || self.has_strings_payload
            || self.has_type_proto_payload
        {
            return Err(Error::Format(format!(
                "{context}: attribute '{}' has a payload type not supported by the P0 graph IR",
                self.name
            )));
        }
        let kind = self.effective_kind().ok_or_else(|| {
            Error::Format(format!(
                "{context}: attribute '{}' has no ONNX attribute type",
                self.name
            ))
        })?;
        match kind {
            1 => Ok(AttributeValue::Float(if self.f_present {
                self.f
            } else {
                0.0
            })),
            2 => Ok(AttributeValue::Int(if self.i_present { self.i } else { 0 })),
            6 => Ok(AttributeValue::Floats(self.floats.clone())),
            7 => Ok(AttributeValue::Ints(self.ints.clone())),
            other => Err(Error::Format(format!(
                "{context}: attribute '{}' has unsupported ONNX attribute type {} ({})",
                self.name,
                other,
                attribute_type_name(other)
            ))),
        }
    }

    pub(crate) fn to_tensor(&self, context: &str) -> Result<ParsedTensor> {
        if self.ref_attr_name.is_some() {
            return Err(Error::Format(format!(
                "{context}: attribute '{}' uses ref_attr_name, which is unsupported",
                self.name
            )));
        }
        let kind = self.effective_kind().ok_or_else(|| {
            Error::Format(format!(
                "{context}: attribute '{}' has no ONNX attribute type",
                self.name
            ))
        })?;
        match kind {
            4 => self.tensor.clone().ok_or_else(|| {
                Error::Format(format!(
                    "{context}: TENSOR attribute '{}' has no tensor payload",
                    self.name
                ))
            }),
            1 => {
                let scalar = if self.f_present { self.f } else { 0.0 };
                let data = edge_core::Tensor::scalar_f32(scalar)?;
                Ok(ParsedTensor {
                    name: self.name.clone(),
                    dtype: DType::F32,
                    shape: Shape::scalar(),
                    data,
                })
            }
            2 => {
                let scalar = if self.i_present { self.i } else { 0 };
                let shape = Shape::scalar();
                let data = edge_core::Tensor::from_i64(shape.clone(), &[scalar])?;
                Ok(ParsedTensor {
                    name: self.name.clone(),
                    dtype: DType::I64,
                    shape,
                    data,
                })
            }
            6 => {
                let shape = Shape::new([self.floats.len()])?;
                let data = edge_core::Tensor::from_f32(shape.clone(), &self.floats)?;
                Ok(ParsedTensor {
                    name: self.name.clone(),
                    dtype: DType::F32,
                    shape,
                    data,
                })
            }
            7 => {
                let shape = Shape::new([self.ints.len()])?;
                let data = edge_core::Tensor::from_i64(shape.clone(), &self.ints)?;
                Ok(ParsedTensor {
                    name: self.name.clone(),
                    dtype: DType::I64,
                    shape,
                    data,
                })
            }
            other => Err(Error::Format(format!(
                "{context}: attribute '{}' has unsupported constant tensor type {} ({})",
                self.name,
                other,
                attribute_type_name(other)
            ))),
        }
    }
}

fn attribute_type_name(code: i64) -> &'static str {
    match code {
        0 => "UNDEFINED",
        1 => "FLOAT",
        2 => "INT",
        3 => "STRING",
        4 => "TENSOR",
        5 => "GRAPH",
        6 => "FLOATS",
        7 => "INTS",
        8 => "STRINGS",
        9 => "TENSORS",
        10 => "GRAPHS",
        11 => "SPARSE_TENSOR",
        12 => "SPARSE_TENSORS",
        13 => "TYPE_PROTO",
        14 => "TYPE_PROTOS",
        _ => "UNKNOWN",
    }
}

pub(crate) fn attributes_from_raw(
    raw_attributes: &[RawAttribute],
    context: &str,
) -> Result<Attributes> {
    let mut attributes = Attributes::new();
    for raw in raw_attributes {
        if raw.name.is_empty() {
            return Err(Error::Format(format!(
                "{context}: node has an attribute with an empty name"
            )));
        }
        if attributes.contains_key(&raw.name) {
            return Err(Error::Format(format!(
                "{context}: duplicate attribute '{}'",
                raw.name
            )));
        }
        attributes.insert(raw.name.clone(), raw.to_attribute_value(context)?);
    }
    Ok(attributes)
}
