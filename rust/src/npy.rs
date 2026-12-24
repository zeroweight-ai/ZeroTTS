//! The slice of `.npy` / `.npz` that ZeroTTS files use: little-endian float32
//! arrays and an int64 scalar.

use anyhow::{Context, Result, bail, ensure};
use std::io::{Cursor, Read, Write};
use std::path::Path;

pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Splits a `.npy` file into (dtype, shape, payload).
fn parse(bytes: &[u8]) -> Result<(String, Vec<usize>, &[u8])> {
    ensure!(
        bytes.len() > 12 && &bytes[..6] == b"\x93NUMPY",
        "not a .npy file"
    );
    let (start, len) = match bytes[6] {
        1 => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        _ => (
            12,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        ),
    };
    let header = bytes
        .get(start..start + len)
        .context("truncated .npy header")?;
    let header = std::str::from_utf8(header)?;
    ensure!(
        !header.contains("'fortran_order': True"),
        "Fortran-order .npy is not supported"
    );
    let field = |key: &str, open: char, close: char| -> Option<&str> {
        let rest = &header[header.find(key)? + key.len()..];
        let rest = &rest[rest.find(open)? + 1..];
        Some(&rest[..rest.find(close)?])
    };
    let dtype = field("'descr':", '\'', '\'').context("no dtype in .npy header")?;
    let shape = field("'shape':", '(', ')')
        .context("no shape in .npy header")?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().context("bad .npy shape"))
        .collect::<Result<Vec<_>>>()?;
    Ok((dtype.to_string(), shape, &bytes[start + len..]))
}

pub fn parse_f32(bytes: &[u8]) -> Result<Array> {
    let (dtype, shape, payload) = parse(bytes)?;
    ensure!(dtype == "<f4", "expected float32 data, found {dtype}");
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .and_then(|n| n.checked_mul(4))
        .context(".npy shape is too large")?;
    let payload = payload.get(..count).context("truncated .npy data")?;
    Ok(Array {
        shape,
        data: f32_from_le(payload),
    })
}

pub fn read_f32(path: &Path) -> Result<Array> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_f32(&bytes).with_context(|| format!("reading {}", path.display()))
}

/// One float32 array out of an `.npz`.
pub fn read_npz_f32(path: &Path, name: &str) -> Result<Array> {
    let file = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("{} is not an .npz file", path.display()))?;
    let Ok(mut entry) = archive.by_name(&format!("{name}.npy")) else {
        bail!("{} has no array named {name}", path.display());
    };
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes)?;
    parse_f32(&bytes).with_context(|| format!("reading {name} in {}", path.display()))
}

fn npy_bytes(dtype: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    // Data must start on a 64-byte boundary; the header ends with a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(payload);
    out
}

/// A voice pack's `voice.npz`, readable by the Python package.
pub fn voice_npz(emb: &[f32], queries: usize, dim: usize) -> Result<Vec<u8>> {
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file("n_voice_queries.npy", options)?;
    zip.write_all(&npy_bytes("<i8", "()", &(queries as i64).to_le_bytes()))?;
    zip.start_file("voice_emb.npy", options)?;
    zip.write_all(&npy_bytes(
        "<f4",
        &format!("(1, {queries}, {dim})"),
        &f32_to_le(emb),
    ))?;
    Ok(zip.finish()?.into_inner())
}

pub fn f32_to_le(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trips() {
        let data = [1.0f32, -2.5, 3.25, 0.0, 5.0, 6.0];
        let bytes = npy_bytes("<f4", "(2, 3)", &f32_to_le(&data));
        let back = parse_f32(&bytes).unwrap();
        assert_eq!(back.shape, [2, 3]);
        assert_eq!(back.data, data);
    }

    #[test]
    fn malformed_files_are_errors() {
        assert!(parse_f32(b"nonsense").is_err());
        let truncated = npy_bytes("<f4", "(1000,)", &[0; 8]);
        assert!(parse_f32(&truncated).is_err());
        let huge = npy_bytes("<f4", "(9223372036854775807, 9)", &[0; 8]);
        assert!(parse_f32(&huge).is_err());
    }
}
