// SPDX-License-Identifier: Apache-2.0
use crate::error::{Error, Result};
use std::fmt;

/// Tensor element data types supported by P0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DType {
    /// IEEE-754 binary32.
    F32 = 1,
    /// Signed 32-bit two's-complement integer.
    I32 = 2,
    /// Signed 64-bit two's-complement integer.
    I64 = 3,
    /// Unsigned 8-bit integer.
    U8 = 4,
}

impl DType {
    /// Size of one element in bytes.
    pub const fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
            DType::U8 => 1,
        }
    }

    /// Canonical short name used in CLI output and fixtures.
    pub const fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
        }
    }

    /// Parse a canonical short name or common Rust-style alias.
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "f32" | "float32" | "float" => Ok(DType::F32),
            "i32" | "int32" => Ok(DType::I32),
            "i64" | "int64" => Ok(DType::I64),
            "u8" | "uint8" => Ok(DType::U8),
            _ => Err(Error::UnsupportedDataType(format!(
                "'{value}' is not one of f32, i32, i64, u8"
            ))),
        }
    }

    /// Stable numeric code stored in native tensor files.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decode the numeric code stored in native tensor files.
    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(DType::F32),
            2 => Ok(DType::I32),
            3 => Ok(DType::I64),
            4 => Ok(DType::U8),
            _ => Err(Error::Format(format!(
                "unknown tensor data type code {code}"
            ))),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
