"""The MOSS-Audio-Tokenizer-Nano decoder in PyTorch — the codec for ``device="cuda"``.

zerotts.codec runs the same decoder from its ONNX graphs on onnxruntime, on the
CPU. On a GPU that becomes the slowest stage of synthesis (several times
slower than the TTS model itself), so with a torch device the decoder runs
here instead, next to the model. Same interface as ``MossCodecDecoder``:
``decode`` for a whole utterance and ``streaming_decoder`` for chunks.

The weights are read from the vendored graph (``onnx/codec/``), so nothing
new is downloaded. A small protobuf reader below pulls the initializers out of
the ``.onnx`` file, which keeps the ``onnx`` package out of the dependencies;
which initializer is which follows from the network's layout, described in
``codec_browser_onnx_meta.json``.

The network (upstream: github.com/OpenMOSS/MOSS-Audio-Tokenizer, Apache-2.0):
16 residual codebooks of dimension 8 are projected to 512 and summed, projected
to 768, then four causal transformers with a fixed attention window each
(500, 800, 1200 and 1600 positions) alternate with reshapes that multiply the
frame rate: x4, x2, x2, x2, then x240, from 12.5 frames/s to 96 000 samples/s.
Those are the two channels of 48 kHz stereo, interleaved; the output is their
mean.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ── reading initializers out of an .onnx file ────────────────────────────────

_ONNX_FLOAT = 1


def _varint(buf: memoryview, i: int) -> tuple:
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7


def _fields(buf: memoryview):
    """(field number, value) for each field of a protobuf message. A value is
    an int for varints and a memoryview for everything length-delimited."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 2:
            n, i = _varint(buf, i)
            value, i = buf[i:i + n], i + n
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield number, value


def _packed_varints(value) -> list:
    if isinstance(value, int):
        return [value]
    out, i = [], 0
    while i < len(value):
        v, i = _varint(value, i)
        out.append(v)
    return out


def read_onnx_initializers(path: Path) -> dict:
    """name -> float32 numpy array, for every float initializer of a graph."""
    path = Path(path)
    model = memoryview(path.read_bytes())
    graph = next(v for n, v in _fields(model) if n == 7)
    data_files: dict = {}
    out = {}
    for number, tensor in _fields(graph):
        if number != 5:
            continue
        dims, dtype, name, raw, floats, external = [], None, None, None, None, {}
        for n, v in _fields(tensor):
            if n == 1:
                dims += _packed_varints(v)
            elif n == 2:
                dtype = v
            elif n == 4:
                floats = v
            elif n == 8:
                name = bytes(v).decode()
            elif n == 9:
                raw = v
            elif n == 13:
                entry = dict(_fields(v))
                external[bytes(entry[1]).decode()] = bytes(entry[2]).decode()
        if dtype != _ONNX_FLOAT:
            continue
        if external:
            location = external["location"]
            if location not in data_files:
                data_files[location] = np.memmap(path.parent / location, dtype=np.uint8, mode="r")
            offset = int(external.get("offset", 0))
            length = int(external.get("length", 4 * int(np.prod(dims, dtype=np.int64))))
            array = data_files[location][offset:offset + length].view(np.float32)
        elif raw is not None:
            array = np.frombuffer(raw, dtype=np.float32)
        else:
            array = np.frombuffer(floats if floats is not None else b"", dtype=np.float32)
        out[name] = np.array(array.reshape(dims), dtype=np.float32)
    return out


# ── the network ──────────────────────────────────────────────────────────────

_N_HEADS = 4
_MAX_PERIOD = 10_000.0
# Queries per attention block in a long decode: the window is at most 1600
# keys, so a block's mask is at most 1024 x 2624 rather than T x T.
_QUERY_BLOCK = 1024


def _rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """RoPE over ADJACENT channel pairs, (B, H, T, D) at positions (T,)."""
    d = x.shape[-1]
    freqs = torch.exp(torch.arange(d // 2, device=x.device, dtype=torch.float32)
                      * (-np.log(_MAX_PERIOD) * 2 / d))
    angles = positions.to(torch.float32)[:, None] * freqs
    cos, sin = angles.cos(), angles.sin()
    re, im = x[..., 0::2], x[..., 1::2]
    return torch.stack([re * cos - im * sin, re * sin + im * cos], dim=-1).flatten(-2)


def _windowed_attention(q, k, v, q_start: int, k_start: int, context: int) -> torch.Tensor:
    """Causal attention limited to the last ``context`` positions.

    q (B, H, n, D) sits at positions q_start.., k and v (B, H, m, D) at
    k_start..; a query at p sees the keys at p - context + 1 .. p.
    """
    n, m = q.shape[2], k.shape[2]
    out = []
    for s in range(0, n, _QUERY_BLOCK):
        e = min(n, s + _QUERY_BLOCK)
        # Keys this block can see, as indices into k.
        lo = max(0, q_start + s - context + 1 - k_start)
        hi = min(m, q_start + e - k_start)
        qp = torch.arange(q_start + s, q_start + e, device=q.device)
        kp = torch.arange(k_start + lo, k_start + hi, device=q.device)
        delta = qp[:, None] - kp[None, :]
        mask = (delta >= 0) & (delta < context)
        out.append(F.scaled_dot_product_attention(
            q[:, :, s:e], k[:, :, lo:hi], v[:, :, lo:hi], mask))
    return out[0] if len(out) == 1 else torch.cat(out, dim=2)


class _Transformer:
    """Input projection, pre-norm layers with layer scale, output projection."""

    def __init__(self, input_proj, layers, output_proj, context: int):
        self.input_proj, self.layers, self.output_proj = input_proj, layers, output_proj
        self.context = context

    def __call__(self, x: torch.Tensor, offset: int, cache: list | None) -> torch.Tensor:
        """(B, C, T) -> (B, C', T). ``offset`` is the position of x's first frame;
        ``cache`` holds each layer's (K, V) for the frames before it, and is
        updated, or is None for a decode with no history."""
        x = x.transpose(1, 2) @ self.input_proj
        B, T, d = x.shape
        positions = torch.arange(offset, offset + T, device=x.device)
        for i, layer in enumerate(self.layers):
            h = F.layer_norm(x, (d,), layer["norm1.weight"], layer["norm1.bias"], 1e-5)
            q, k, v = (h @ layer["in_proj"]).view(B, T, 3, _N_HEADS, -1).permute(2, 0, 3, 1, 4)
            q, k = _rope(q, positions), _rope(k, positions)
            k_start = offset
            if cache is not None:
                if cache[i] is not None:
                    past_k, past_v = cache[i]
                    k_start -= past_k.shape[2]
                    k, v = torch.cat([past_k, k], dim=2), torch.cat([past_v, v], dim=2)
                keep = min(k.shape[2], self.context - 1)
                cache[i] = (k[:, :, -keep:], v[:, :, -keep:]) if keep else None
            attn = _windowed_attention(q, k, v, offset, k_start, self.context)
            x = x + layer["layer_scale_1.scale"] * (attn.transpose(1, 2).reshape(B, T, d)
                                                    @ layer["out_proj"])
            h = F.layer_norm(x, (d,), layer["norm2.weight"], layer["norm2.bias"], 1e-5)
            x = x + layer["layer_scale_2.scale"] * (F.gelu(h @ layer["ffn0"]) @ layer["ffn2"])
        return (x @ self.output_proj).transpose(1, 2)


def _unpatch(x: torch.Tensor, h: int) -> torch.Tensor:
    """(B, D*h, L) -> (B, D, L*h): the decoder's upsampling."""
    b, dh, length = x.shape
    return x.reshape(b, dh // h, h, length).permute(0, 1, 3, 2).reshape(b, dh // h, length * h)


class TorchCodecDecoder:
    """Args:
        codec_dir: directory holding the decoder graphs and
            ``codec_browser_onnx_meta.json`` (``<model>/onnx/codec``).
        device: a torch device.
    """

    def __init__(self, codec_dir: str | Path, device: str | torch.device = "cuda"):
        codec_dir = Path(codec_dir)
        meta = json.loads((codec_dir / "codec_browser_onnx_meta.json").read_text(encoding="utf-8"))
        cfg = meta["codec_config"]
        self.sample_rate = int(cfg["sample_rate"])
        self.num_channels = int(cfg["channels"])
        self.frame_size = int(cfg["downsample_rate"])
        self.frame_rate = self.sample_rate / self.frame_size
        self.num_codebooks = int(cfg["num_quantizers"])
        self.device = torch.device(device)

        weights = read_onnx_initializers(codec_dir / meta["files"]["decode_full"])
        t = {name: torch.from_numpy(a).to(self.device) for name, a in weights.items()}

        def numbered(prefix: str) -> list:
            names = [n for n in t if n.startswith(prefix)]
            return [t[n] for n in sorted(names, key=lambda n: int(n.rsplit("_", 1)[1]))]

        # The quantizer: codebooks and biases by name; the 1x1 convolutions
        # (weight norm already folded in) are anonymous, in quantizer order,
        # then the output projection.
        K = self.num_codebooks
        convs = numbered("onnx::Conv_")
        if len(convs) != K + 1:
            raise ValueError(f"expected {K + 1} quantizer projections, found {len(convs)}")
        q = "model.quantizer."
        self.codebooks = torch.stack(
            [t[f"{q}quantizers.{i}.codebook.weight"] for i in range(K)])  # (K, V, 8)
        self.code_proj = torch.stack([c[:, :, 0] for c in convs[:K]])  # (K, 512, 8)
        self.code_bias = torch.stack(
            [t[f"{q}quantizers.{i}.out_proj.bias"] for i in range(K)]).sum(0)
        self.output_proj, self.output_bias = convs[K][:, :, 0], t[f"{q}output_proj.bias"]

        # The decoder: transformers at the odd indices, each an input
        # projection, four matrices per layer (attention in and out, FFN in and
        # out) and an output projection — in that order among the anonymous
        # MatMul initializers. Contexts come from the streaming section.
        contexts = {spec["decoder_index"]: int(spec["context"])
                    for spec in meta["streaming_decode"]["attention_caches"]}
        matmuls = iter(numbered("onnx::MatMul_"))
        self.stages = []
        stage_indices = sorted({int(m.group(1)) for n in t
                                if (m := re.match(r"model\.decoder\.(\d+)\.transformer", n))})
        for index in range(max(stage_indices) + 2):
            if index not in stage_indices:
                continue
            prefix = f"model.decoder.{index}.transformer.layers."
            n_layers = len({n[len(prefix):].split(".")[0] for n in t if n.startswith(prefix)})
            input_proj = next(matmuls)
            layers = []
            for i in range(n_layers):
                layer = {k: t[f"{prefix}{i}.{k}"] for k in (
                    "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
                    "layer_scale_1.scale", "layer_scale_2.scale")}
                layer.update(zip(("in_proj", "out_proj", "ffn0", "ffn2"),
                                 (next(matmuls) for _ in range(4))))
                layers.append(layer)
            self.stages.append(_Transformer(input_proj, layers, next(matmuls), contexts[index]))
        if next(matmuls, None) is not None:
            raise ValueError("unexpected extra matrices in the codec graph")

        # The upsampling before each transformer, and after the last: whatever
        # turns 768 channels at 12.5 Hz into one channel at 2 x sample_rate.
        widths = [s.input_proj.shape[0] for s in self.stages]
        self.patches = [self.output_proj.shape[0] // widths[0]]
        self.patches += [s.output_proj.shape[1] // w for s, w in zip(self.stages, widths[1:])]
        self.patches.append(self.stages[-1].output_proj.shape[1])
        if int(np.prod(self.patches)) != self.frame_size * self.num_channels:
            raise ValueError(f"codec upsampling {self.patches} does not reach {self.frame_size} "
                             f"samples x {self.num_channels} channels per frame")

    @torch.inference_mode()
    def _decode(self, codes_bkt, state: dict | None) -> np.ndarray:
        codes = torch.as_tensor(np.asarray(codes_bkt), device=self.device).long()
        if codes.ndim == 2:
            codes = codes[None]
        B, K, T = codes.shape
        if T == 0:
            return np.zeros((B, 0), dtype=np.float32)
        # (B, K, T, 8) code vectors -> (B, 512, T), summed over codebooks.
        vectors = torch.stack([self.codebooks[i][codes[:, i]] for i in range(K)], dim=1)
        x = torch.einsum("bktc,kdc->bdt", vectors, self.code_proj) + self.code_bias[:, None]
        x = torch.einsum("bdt,od->bot", x, self.output_proj) + self.output_bias[:, None]

        offset = 0 if state is None else state["frames"]
        rate = 1
        for i, stage in enumerate(self.stages):
            x = _unpatch(x, self.patches[i])
            rate *= self.patches[i]
            cache = None if state is None else state["caches"][i]
            x = stage(x, offset * rate, cache)
        x = _unpatch(x, self.patches[-1])  # (B, 1, T * frame_size * channels)
        if state is not None:
            state["frames"] += T
        audio = x.reshape(B, -1, self.num_channels).mean(-1)
        return audio.float().cpu().numpy()

    def decode(self, codes_bkt: np.ndarray) -> np.ndarray:
        """(B, K, T) int codes -> (B, T_audio) float32 mono at sample_rate."""
        return self._decode(codes_bkt, None)

    def streaming_decoder(self) -> TorchStreamingDecoder:
        """A decoder that keeps the transformers' attention history across
        chunks; call ``decode_chunk`` per chunk, then ``close``."""
        return TorchStreamingDecoder(self)


class TorchStreamingDecoder:
    """Chunk-by-chunk decoding. Every chunk is decoded against the frames
    before it, so the chunks join up to what ``decode`` gives for the whole."""

    def __init__(self, codec: TorchCodecDecoder):
        self._codec = codec
        self._reset_state()

    def _reset_state(self) -> None:
        self._state = {"frames": 0,
                       "caches": [[None] * len(s.layers) for s in self._codec.stages]}

    def decode_chunk(self, codes_bkt: np.ndarray) -> np.ndarray:
        """(1, K, n) int codes -> (1, chunk_samples) float32 mono."""
        return self._codec._decode(codes_bkt, self._state)

    def close(self) -> None:
        self._reset_state()
