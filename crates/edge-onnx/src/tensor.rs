// SPDX-License-Identifier: Apache-2.0
use crate::wire::{append_f32, append_f32_bits, append_varints, format_error, Reader};
use crate::OnnxLimits;
use edge_core::{DType, Error, Result, Shape, Tensor};
use std::collections::BTreeSet;

/// A parsed ONNX TensorProto after it has been converted to a native tensor.
#[derive(Debug, Clone)]
pub(crate) struct ParsedTensor {
    pub(crate) name: String,
    pub(crate) dtype: DType,
    pub(crate) shape: Shape,
    pub(crate) data: Tensor,
}

pub(crate) fn onnx_dtype(code: i64, context: &str) -> Result<DType> {
    match code {
        1 => Ok(DType::F32),
        2 => Ok(DType::U8),
        6 => Ok(DType::I32),
        7 => Ok(DType::I64),
        other => Err(Error::Format(format!(
            "{context}: ONNX tensor data type {other} is not supported \
             (supported: FLOAT=1, UINT8=2, INT32=6, INT64=7)"
        ))),
    }
}

pub(crate) fn parse_tensor(
    bytes: &[u8],
    base_offset: usize,
    limits: &OnnxLimits,
) -> Result<ParsedTensor> {
    let mut reader = Reader::new(bytes, base_offset);
    let mut name = String::new();
    let mut dims_raw: Vec<i64> = Vec::new();
    let mut data_type: Option<i64> = None;
    let mut float_data: Vec<f32> = Vec::new();
    let mut int32_values: Vec<i64> = Vec::new();
    let mut int64_values: Vec<i64> = Vec::new();
    let mut raw_data: Option<Vec<u8>> = None;
    let mut sources: BTreeSet<&'static str> = BTreeSet::new();

    while !reader.is_empty() {
        let field_offset = reader.offset();
        let (field, wire) = reader.read_key()?;
        match field {
            1 => append_varints(&mut reader, wire, &mut dims_raw)?,
            2 => {
                if wire != 0 {
                    return Err(format_error(field_offset, "data_type must be a varint"));
                }
                data_type = Some(reader.read_varint()? as i64);
            }
            3 => {
                return Err(Error::Format(
                    "ONNX tensor segments are not supported by P0".into(),
                ));
            }
            4 => {
                sources.insert("float_data");
                append_f32(&mut reader, wire, &mut float_data)?;
            }
            5 => {
                sources.insert("int32_data");
                append_varints(&mut reader, wire, &mut int32_values)?;
            }
            6 => {
                return Err(Error::Format(
                    "ONNX string tensors are not supported by P0".into(),
                ));
            }
            7 => {
                sources.insert("int64_data");
                append_varints(&mut reader, wire, &mut int64_values)?;
            }
            8 => {
                name = reader.read_string("tensor name")?;
            }
            9 => {
                sources.insert("raw_data");
                if wire != 2 {
                    return Err(format_error(
                        field_offset,
                        "raw_data must be length-delimited",
                    ));
                }
                let start = field_offset;
                let data = reader.read_len_bytes("raw_data")?.to_vec();
                if raw_data.replace(data).is_some() {
                    return Err(format_error(start, "tensor has multiple raw_data fields"));
                }
            }
            10 => {
                return Err(Error::Format(format!(
                    "tensor '{name}': double_data is not supported by P0"
                )));
            }
            11 => {
                return Err(Error::Format(format!(
                    "tensor '{name}': uint64_data is not supported by P0"
                )));
            }
            12 => {
                let _ = reader.read_string("tensor doc_string")?;
            }
            13 => {
                return Err(Error::Format(format!(
                    "tensor '{name}': external ONNX data is not supported by P0"
                )));
            }
            14 => {
                if wire != 0 {
                    return Err(format_error(field_offset, "data_location must be a varint"));
                }
                let location = reader.read_varint()?;
                if location != 0 {
                    return Err(Error::Format(format!(
                        "tensor '{name}': external ONNX data (data_location={location}) is not supported by P0"
                    )));
                }
            }
            _ => reader.skip(wire)?,
        }
    }

    let data_type = data_type
        .ok_or_else(|| Error::Format(format!("tensor '{name}': missing ONNX tensor data_type")))?;
    let dtype = onnx_dtype(data_type, &format!("tensor '{name}'"))?;
    let mut dims = Vec::with_capacity(dims_raw.len());
    for dim in dims_raw {
        let converted = usize::try_from(dim).map_err(|_| {
            Error::Format(format!(
                "tensor '{name}': negative or oversized dimension {dim}"
            ))
        })?;
        dims.push(converted);
    }
    let shape = Shape::new(dims)
        .map_err(|error| Error::Format(format!("tensor '{name}': invalid shape: {error}")))?;
    let element_count = shape.num_elements();
    let byte_len = element_count
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::Format(format!("tensor '{name}': byte size overflows usize")))?;
    if byte_len > limits.max_tensor_bytes {
        return Err(Error::Format(format!(
            "tensor '{name}': {byte_len} bytes exceeds max_tensor_bytes {}",
            limits.max_tensor_bytes
        )));
    }

    let nonempty_sources: Vec<&str> = sources
        .iter()
        .copied()
        .filter(|source| match *source {
            "float_data" => !float_data.is_empty(),
            "int32_data" => !int32_values.is_empty(),
            "int64_data" => !int64_values.is_empty(),
            "raw_data" => raw_data.as_ref().is_some_and(|data| !data.is_empty()),
            _ => false,
        })
        .collect();
    if nonempty_sources.len() > 1 {
        return Err(Error::Format(format!(
            "tensor '{name}': multiple data fields are populated: {}",
            nonempty_sources.join(", ")
        )));
    }
    if element_count > 0 && nonempty_sources.is_empty() {
        return Err(Error::Format(format!(
            "tensor '{name}': {element_count} elements are expected but no data field is populated"
        )));
    }

    let data = if let Some(raw) = raw_data.filter(|raw| !raw.is_empty()) {
        if raw.len() != byte_len {
            return Err(Error::Format(format!(
                "tensor '{name}': raw_data has {} bytes, expected {byte_len}",
                raw.len()
            )));
        }
        match dtype {
            DType::U8 => Tensor::from_u8(shape.clone(), &raw)?,
            DType::F32 => {
                let mut values = Vec::with_capacity(element_count);
                append_f32_bits(&raw, &mut values)
                    .map_err(|error| Error::Format(format!("tensor '{name}': {error}")))?;
                Tensor::from_f32(shape.clone(), &values)?
            }
            DType::I32 => {
                if raw.len() % 4 != 0 {
                    return Err(Error::Format(format!(
                        "tensor '{name}': raw i32 data is not a multiple of four"
                    )));
                }
                let values: Vec<i32> = raw
                    .chunks_exact(4)
                    .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                Tensor::from_i32(shape.clone(), &values)?
            }
            DType::I64 => {
                let values: Vec<i64> = raw
                    .chunks_exact(8)
                    .map(|chunk| {
                        i64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ])
                    })
                    .collect();
                Tensor::from_i64(shape.clone(), &values)?
            }
        }
    } else {
        match dtype {
            DType::F32 => {
                if float_data.len() != element_count {
                    return Err(Error::Format(format!(
                        "tensor '{name}': float_data has {} values, expected {element_count}",
                        float_data.len()
                    )));
                }
                Tensor::from_f32(shape.clone(), &float_data)?
            }
            DType::I32 => {
                if int32_values.len() != element_count {
                    return Err(Error::Format(format!(
                        "tensor '{name}': int32_data has {} values, expected {element_count}",
                        int32_values.len()
                    )));
                }
                let values: Vec<i32> = int32_values
                    .iter()
                    .map(|value| i32::try_from(*value))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| {
                        Error::Format(format!(
                            "tensor '{name}': int32_data value is outside i32 range"
                        ))
                    })?;
                Tensor::from_i32(shape.clone(), &values)?
            }
            DType::I64 => {
                if int64_values.len() != element_count {
                    return Err(Error::Format(format!(
                        "tensor '{name}': int64_data has {} values, expected {element_count}",
                        int64_values.len()
                    )));
                }
                Tensor::from_i64(shape.clone(), &int64_values)?
            }
            DType::U8 => {
                if int32_values.len() != element_count {
                    return Err(Error::Format(format!(
                        "tensor '{name}': uint8 tensor requires raw_data or {element_count} int32_data values, got {}",
                        int32_values.len()
                    )));
                }
                let values: Vec<u8> = int32_values
                    .iter()
                    .map(|value| u8::try_from(*value))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| {
                        Error::Format(format!("tensor '{name}': uint8 value is outside 0..=255"))
                    })?;
                Tensor::from_u8(shape.clone(), &values)?
            }
        }
    };
    Ok(ParsedTensor {
        name,
        dtype,
        shape,
        data,
    })
}
