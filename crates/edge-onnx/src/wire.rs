// SPDX-License-Identifier: Apache-2.0
use edge_core::{Error, Result};

pub(crate) fn format_error(offset: usize, message: impl AsRef<str>) -> Error {
    Error::Format(format!("ONNX at byte {offset}: {}", message.as_ref()))
}

/// Bounds-checked protobuf wire reader. All offsets in errors are absolute byte
/// positions inside the complete model buffer.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    position: usize,
    base_offset: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8], base_offset: usize) -> Self {
        Self {
            data,
            position: 0,
            base_offset,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.position >= self.data.len()
    }

    pub(crate) fn offset(&self) -> usize {
        self.base_offset + self.position
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| format_error(self.offset(), "length overflow"))?;
        if end > self.data.len() {
            return Err(format_error(
                self.offset(),
                format!(
                    "truncated message: need {length} bytes, only {} remain",
                    self.data.len() - self.position
                ),
            ));
        }
        let slice = &self.data[self.position..end];
        self.position = end;
        Ok(slice)
    }

    pub(crate) fn read_varint(&mut self) -> Result<u64> {
        let start = self.offset();
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .take(1)?
                .first()
                .ok_or_else(|| format_error(start, "truncated varint"))?;
            if shift == 63 && byte > 1 {
                return Err(format_error(start, "varint overflows 64 bits"));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(format_error(start, "varint is longer than 10 bytes"))
    }

    pub(crate) fn read_key(&mut self) -> Result<(u32, u8)> {
        let start = self.offset();
        let key = self.read_varint()?;
        let field = key >> 3;
        let wire = (key & 7) as u8;
        if field == 0 || field > u64::from(u32::MAX) {
            return Err(format_error(start, format!("invalid field number {field}")));
        }
        if wire > 5 {
            return Err(format_error(
                start,
                format!("wire type {wire} is not supported by protobuf"),
            ));
        }
        Ok((field as u32, wire))
    }

    pub(crate) fn read_len_bytes(&mut self, what: &str) -> Result<&'a [u8]> {
        let start = self.offset();
        let length = self.read_varint()?;
        let length = usize::try_from(length)
            .map_err(|_| format_error(start, format!("{what} length does not fit in usize")))?;
        self.take(length)
    }

    pub(crate) fn read_string(&mut self, what: &str) -> Result<String> {
        let start = self.offset();
        let bytes = self.read_len_bytes(what)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| format_error(start, format!("{what} is not valid UTF-8")))
    }

    pub(crate) fn read_fixed32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(crate) fn read_fixed64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub(crate) fn skip(&mut self, wire: u8) -> Result<()> {
        match wire {
            0 => {
                let _ = self.read_varint()?;
            }
            1 => {
                let _ = self.take(8)?;
            }
            2 => {
                let _ = self.read_len_bytes("skipped field")?;
            }
            5 => {
                let _ = self.take(4)?;
            }
            3 | 4 => {
                return Err(format_error(
                    self.offset(),
                    "deprecated protobuf group wire types are not supported",
                ));
            }
            _ => {
                return Err(format_error(
                    self.offset(),
                    format!("unknown protobuf wire type {wire}"),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn sub_reader(&mut self, what: &str) -> Result<Reader<'a>> {
        let start = self.offset();
        let bytes = self.read_len_bytes(what)?;
        Ok(Reader::new(bytes, start))
    }
}

/// Decode an unpacked or packed repeated int64/varint field into `output`.
pub(crate) fn append_varints(
    reader: &mut Reader<'_>,
    wire: u8,
    output: &mut Vec<i64>,
) -> Result<()> {
    match wire {
        0 => output.push(reader.read_varint()? as i64),
        2 => {
            let mut packed = reader.sub_reader("packed integer field")?;
            while !packed.is_empty() {
                output.push(packed.read_varint()? as i64);
            }
        }
        _ => {
            return Err(format_error(
                reader.offset(),
                "integer field has an unexpected wire type",
            ));
        }
    }
    Ok(())
}

/// Decode an unpacked or packed repeated fixed32/f32 field into `output`.
pub(crate) fn append_f32(reader: &mut Reader<'_>, wire: u8, output: &mut Vec<f32>) -> Result<()> {
    match wire {
        5 => output.push(f32::from_bits(reader.read_fixed32()?)),
        2 => {
            let start = reader.offset();
            let bytes = reader.read_len_bytes("packed float field")?;
            if bytes.len() % 4 != 0 {
                return Err(format_error(
                    start,
                    "packed float field length is not a multiple of four",
                ));
            }
            for chunk in bytes.chunks_exact(4) {
                output.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        _ => {
            return Err(format_error(
                reader.offset(),
                "float field has an unexpected wire type",
            ));
        }
    }
    Ok(())
}

pub(crate) fn append_f32_bits(bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    if bytes.len() % 4 != 0 {
        return Err(Error::Format(
            "raw float data length is not a multiple of four".into(),
        ));
    }
    for chunk in bytes.chunks_exact(4) {
        output.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(())
}
