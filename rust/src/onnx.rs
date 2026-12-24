//! Reads weights out of an ONNX file: just enough protobuf to find a node by
//! name and the tensor it uses.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;

enum Field<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

/// The fields of one protobuf message, as (number, value).
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.0.split_first().context("truncated ONNX file")?;
            self.0 = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        bail!("malformed ONNX file")
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (head, rest) = self
            .0
            .split_at_checked(len)
            .context("truncated ONNX file")?;
        self.0 = rest;
        Ok(head)
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Field::Int(self.varint()?),
            1 => Field::Bytes(self.take(8)?),
            2 => {
                let len = self.varint()?.try_into()?;
                Field::Bytes(self.take(len)?)
            }
            5 => Field::Bytes(self.take(4)?),
            other => bail!("malformed ONNX file (wire type {other})"),
        };
        Ok(Some((key >> 3, value)))
    }
}

/// How a tensor's bytes are stored, by ONNX's number for it.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F32 = 1,
    U8 = 2,
    I8 = 3,
}

struct Tensor<'a> {
    kind: Kind,
    dims: Vec<usize>,
    data: &'a [u8],
}

struct Node<'a> {
    name: &'a str,
    inputs: Vec<&'a str>,
}

/// A graph's nodes and weights. In a graph quantized by onnxruntime, weights are
/// found by the names they had before, and converted back.
pub struct Graph<'a> {
    nodes: Vec<Node<'a>>,
    tensors: HashMap<&'a str, Tensor<'a>>,
}

impl<'a> Graph<'a> {
    pub fn parse(file: &'a [u8]) -> Result<Self> {
        let mut model = Fields(file);
        let graph = loop {
            match model.next()?.context("no graph in the ONNX file")? {
                (7, Field::Bytes(graph)) => break graph,
                _ => continue,
            }
        };
        let (mut nodes, mut tensors) = (Vec::new(), HashMap::new());
        let mut fields = Fields(graph);
        while let Some(field) = fields.next()? {
            match field {
                (1, Field::Bytes(node)) => nodes.push(parse_node(node)?),
                (5, Field::Bytes(tensor)) => tensors.extend(parse_tensor(tensor)?),
                _ => {}
            }
        }
        Ok(Self { nodes, tensors })
    }

    pub fn is_quantized(&self) -> bool {
        self.tensors.keys().any(|name| name.ends_with(QUANTIZED))
    }

    pub fn has_node(&self, name: &str) -> bool {
        self.node(name).is_some()
    }

    /// The number of values in a weight.
    pub fn size(&self, name: &str) -> Result<usize> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("no weight {name}"))?;
        Ok(tensor.dims.iter().product())
    }

    /// A weight by its own name.
    pub fn weight(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.read(name, dims)
            .with_context(|| format!("no weight {name} of shape {dims:?}"))
    }

    /// The weight that the node called `node` uses.
    pub fn used_by(&self, node: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.node(node)
            .and_then(|n| n.inputs.iter().find_map(|input| self.read(input, dims)))
            .with_context(|| format!("{node} has no weight of shape {dims:?}"))
    }

    fn node(&self, name: &str) -> Option<&Node<'a>> {
        self.nodes
            .iter()
            .find(|n| n.name.strip_suffix("_quant").unwrap_or(n.name) == name)
    }

    fn read(&self, name: &str, dims: &[usize]) -> Option<Vec<f32>> {
        let tensor = self.tensors.get(name).filter(|t| t.dims == dims)?;
        if tensor.kind == Kind::F32 {
            return Some(floats(tensor.data));
        }
        let base = name.strip_suffix(QUANTIZED)?;
        let scale = self.tensors.get(format!("{base}_scale").as_str())?;
        let zero = self.tensors.get(format!("{base}_zero_point").as_str())?;
        let scale = *floats(scale.data).first()?;
        let int = |byte: &u8| match tensor.kind {
            Kind::I8 => i32::from(byte.cast_signed()),
            _ => i32::from(*byte),
        };
        let zero = int(zero.data.first()?);
        Some(
            tensor
                .data
                .iter()
                .map(|byte| (int(byte) - zero) as f32 * scale)
                .collect(),
        )
    }
}

const QUANTIZED: &str = "_quantized";

fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn parse_node(bytes: &[u8]) -> Result<Node<'_>> {
    let mut node = Node {
        name: "",
        inputs: Vec::new(),
    };
    let mut fields = Fields(bytes);
    while let Some(field) = fields.next()? {
        match field {
            (1, Field::Bytes(input)) => node.inputs.push(std::str::from_utf8(input)?),
            (3, Field::Bytes(name)) => node.name = std::str::from_utf8(name)?,
            _ => {}
        }
    }
    Ok(node)
}

/// `None` for types that no weight has and for data kept outside the file.
fn parse_tensor(bytes: &[u8]) -> Result<Option<(&str, Tensor<'_>)>> {
    let (mut name, mut kind, mut dims, mut data) = ("", None, Vec::new(), None);
    let mut fields = Fields(bytes);
    while let Some(field) = fields.next()? {
        match field {
            (1, Field::Int(dim)) => dims.push(dim as usize),
            (1, Field::Bytes(packed)) => {
                let mut packed = Fields(packed);
                while !packed.0.is_empty() {
                    dims.push(packed.varint()? as usize);
                }
            }
            (2, Field::Int(value)) => {
                kind = [Kind::F32, Kind::U8, Kind::I8]
                    .into_iter()
                    .find(|&k| k as u64 == value);
            }
            // Raw bytes or a list of floats, which look the same.
            (9 | 4, Field::Bytes(value)) => data = Some(value),
            // A list of integers, supported only for a zero point of 0.
            (5, Field::Bytes(value @ [0])) => data = Some(value),
            (8, Field::Bytes(value)) => name = std::str::from_utf8(value)?,
            _ => {}
        }
    }
    let Some((kind, data)) = kind.zip(data) else {
        return Ok(None);
    };
    let width = if kind == Kind::F32 { 4 } else { 1 };
    let size = dims
        .iter()
        .try_fold(width, |n: usize, &dim| n.checked_mul(dim));
    Ok((Some(data.len()) == size).then_some((name, Tensor { kind, dims, data })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(number: u8, bytes: &[u8]) -> Vec<u8> {
        [
            &[
                number << 3 | 2,
                bytes.len() as u8 & 0x7f | 0x80,
                (bytes.len() >> 7) as u8,
            ],
            bytes,
        ]
        .concat()
    }

    fn tensor(name: &[u8], kind: Kind, dims: &[u8], data: &[u8]) -> Vec<u8> {
        let dims = dims.iter().flat_map(|&dim| [1 << 3, dim]).collect();
        let kind = vec![2 << 3, kind as u8];
        field(5, &[dims, kind, field(8, name), field(9, data)].concat())
    }

    #[test]
    fn finds_the_weight_a_node_uses() {
        let node = |weight, name| {
            field(
                1,
                &[field(1, b"x"), field(1, weight), field(3, name)].concat(),
            )
        };
        let graph = [
            node(b"w", b"/a"),
            node(b"v_quantized", b"/b_quant"),
            tensor(
                b"w",
                Kind::F32,
                &[2],
                &[1.5f32, -2.0].map(f32::to_le_bytes).concat(),
            ),
            tensor(b"v_quantized", Kind::I8, &[1, 2], &[3, 0xff]),
            tensor(b"v_scale", Kind::F32, &[], &0.5f32.to_le_bytes()),
            tensor(b"v_zero_point", Kind::I8, &[], &[1]),
        ];
        let file = field(7, &graph.concat());

        let graph = Graph::parse(&file).unwrap();
        assert!(graph.is_quantized());
        assert_eq!(graph.used_by("/a", &[2]).unwrap(), [1.5, -2.0]);
        assert_eq!(graph.used_by("/b", &[1, 2]).unwrap(), [1.0, -1.0]);
        assert!(graph.used_by("/a", &[3]).is_err());
        for len in 0..file.len() {
            assert!(Graph::parse(&file[..len]).is_err());
        }
    }
}
