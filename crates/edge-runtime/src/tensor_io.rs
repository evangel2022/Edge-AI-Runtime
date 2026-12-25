// SPDX-License-Identifier: Apache-2.0
//! Small native tensor file format (`ETNF`) used by the CLI and test fixtures.

use edge_core::{DType, Error, Result, Shape, Tensor};
use std::fs;
use std::path::Path;

const MAGIC: &[u8; 4] = b"ETNF";
const VERSION: u16 = 1;
const MAX_RANK: usize = 16;

/// Encode a tensor as a versioned, little-endian ETNF byte buffer.
///
/// Layout: magic `ETNF`, u16 version, u8 dtype code, u8 reserved, u32 rank,
/// `rank` × u64 dimensions, u64 data byte length, then contiguous little-endian
/// values. Non-contiguous tensors are made contiguous before encoding.
pub fn encode_tensor(tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.rank() > MAX_RANK {
        return Err(Error::Format(format!(
            "ETNF supports rank at most {MAX_RANK}, got {}",
            tensor.rank()
        )));
    }
    let contiguous;
    let tensor = if tensor.is_contiguous() {
        tensor
    } else {
        contiguous = tensor.to_contiguous()?;
        &contiguous
    };
    let rank = u32::try_from(tensor.rank())
        .map_err(|_| Error::Format("tensor rank does not fit u32".into()))?;
    let byte_len = u64::try_from(tensor.byte_len())
        .map_err(|_| Error::Format("tensor byte length does not fit u64".into()))?;
    let mut bytes = Vec::with_capacity(20 + tensor.rank() * 8 + tensor.byte_len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.push(tensor.dtype().code());
    bytes.push(0);
    bytes.extend_from_slice(&rank.to_le_bytes());
    for &dim in tensor.shape().dims() {
        let dim = u64::try_from(dim)
            .map_err(|_| Error::Format("tensor dimension does not fit u64".into()))?;
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    bytes.extend_from_slice(&byte_len.to_le_bytes());
    match tensor.dtype() {
        DType::F32 => {
            for value in tensor.as_f32()? {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        DType::I32 => {
            for value in tensor.as_i32()? {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        DType::I64 => {
            for value in tensor.as_i64()? {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        DType::U8 => bytes.extend_from_slice(tensor.as_u8()?),
    }
    Ok(bytes)
}

/// Decode and validate an ETNF buffer, returning an owning contiguous tensor.
pub fn decode_tensor(bytes: &[u8]) -> Result<Tensor> {
    if bytes.len() < 20 || &bytes[..4] != MAGIC {
        return Err(Error::Format(
            "invalid ETNF header: expected at least 20 bytes beginning with 'ETNF'".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != VERSION {
        return Err(Error::Format(format!(
            "unsupported ETNF version {version}; expected {VERSION}"
        )));
    }
    let dtype = DType::from_code(bytes[6])?;
    if bytes[7] != 0 {
        return Err(Error::Format(
            "ETNF reserved header byte must be zero".into(),
        ));
    }
    let rank = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if rank > MAX_RANK {
        return Err(Error::Format(format!(
            "ETNF rank {rank} exceeds maximum {MAX_RANK}"
        )));
    }
    let dims_end = 12usize
        .checked_add(
            rank.checked_mul(8)
                .ok_or_else(|| Error::Format("ETNF header size overflow".into()))?,
        )
        .ok_or_else(|| Error::Format("ETNF header size overflow".into()))?;
    let data_len_end = dims_end
        .checked_add(8)
        .ok_or_else(|| Error::Format("ETNF header size overflow".into()))?;
    if bytes.len() < data_len_end {
        return Err(Error::Format("truncated ETNF header".into()));
    }
    let mut dims = Vec::with_capacity(rank);
    for index in 0..rank {
        let start = 12 + index * 8;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[start..start + 8]);
        let dim = usize::try_from(u64::from_le_bytes(raw))
            .map_err(|_| Error::Format("ETNF dimension does not fit usize".into()))?;
        dims.push(dim);
    }
    let mut raw_len = [0u8; 8];
    raw_len.copy_from_slice(&bytes[dims_end..data_len_end]);
    let declared_len = usize::try_from(u64::from_le_bytes(raw_len))
        .map_err(|_| Error::Format("ETNF byte length does not fit usize".into()))?;
    let shape = Shape::new(dims)?;
    let expected_len = shape
        .num_elements()
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::Format("ETNF tensor size overflow".into()))?;
    if declared_len != expected_len {
        return Err(Error::Format(format!(
            "ETNF data length {declared_len} does not match shape {shape} and dtype {dtype} ({expected_len} bytes)"
        )));
    }
    let data = &bytes[data_len_end..];
    if data.len() != declared_len {
        return Err(Error::Format(format!(
            "ETNF payload has {} bytes, header declares {declared_len}",
            data.len()
        )));
    }
    match dtype {
        DType::F32 => {
            let values: Vec<f32> = data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Tensor::from_f32(shape, &values)
        }
        DType::I32 => {
            let values: Vec<i32> = data
                .chunks_exact(4)
                .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Tensor::from_i32(shape, &values)
        }
        DType::I64 => {
            let values: Vec<i64> = data
                .chunks_exact(8)
                .map(|chunk| {
                    i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect();
            Tensor::from_i64(shape, &values)
        }
        DType::U8 => Tensor::from_u8(shape, data),
    }
}

/// Write an ETNF tensor file.
pub fn write_tensor_file(path: impl AsRef<Path>, tensor: &Tensor) -> Result<()> {
    let path = path.as_ref();
    let bytes = encode_tensor(tensor)?;
    fs::write(path, bytes).map_err(|error| Error::io(path.display().to_string(), error))
}

/// Read and decode an ETNF tensor file.
pub fn read_tensor_file(path: impl AsRef<Path>) -> Result<Tensor> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|error| Error::io(path.display().to_string(), error))?;
    decode_tensor(&bytes)
}
