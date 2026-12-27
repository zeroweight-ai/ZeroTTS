"""PyTorch inference for the two transformers — what ``device="cuda"`` runs.

The same network as the three TTS graphs under ``onnx/``, with the same weights,
read from ``model.safetensors``. :class:`TorchEngine` does the three things the
synthesis loop asks of those graphs: build the ``[voice | soa]`` prefix, advance
it by one frame, and decode a frame. The loop itself, the tokenizer, the voices
and the codec are shared with the ONNX path (zerotts.synthesizer).

The model:

  * a bidirectional **text encoder**, run once per utterance;
  * a causal **global transformer** over ``[voice | soa | audio frames]``, which
    reads the text through cross-attention in every layer;
  * a small **local transformer** over one frame's channels: depth 0 decides
    continue or stop, depths 1..K are the frame's K codebooks, each predicted
    from the ones before it.

torch is an optional dependency (``pip install "zerotts[torch]"``), so nothing
else in the package imports this module at import time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .hub import TORCH_WEIGHTS_FILE

# The local transformer's head count is the one dimension that neither
# config.json nor a tensor's shape records.
LOCAL_N_HEADS = 8

# Frames of self-attention cache to allocate up front (~20 s); doubled as needed.
_INITIAL_CACHE_FRAMES = 256


# ── layers ───────────────────────────────────────────────────────────────────

def _rope(positions: torch.Tensor, d_head: int) -> tuple:
    """(cos, sin), each (T, d_head / 2), for absolute positions (T,)."""
    half = torch.arange(d_head // 2, device=positions.device, dtype=torch.float32)
    freqs = torch.exp(-np.log(10_000.0) * half * 2.0 / d_head)
    angles = positions.to(torch.float32)[:, None] * freqs
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, rope: tuple) -> torch.Tensor:
    """Apply RoPE to (B, H, T, d_head); a rotated pair is two ADJACENT channels."""
    cos, sin = rope
    re, im = x[..., 0::2], x[..., 1::2]
    return torch.stack([re * cos - im * sin, re * sin + im * cos], dim=-1).flatten(-2)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d) -> (B, H, T, d_head)"""
        return x.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)

    def attend(self, q, k, v, mask=None) -> torch.Tensor:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # Index 2 was dropout in training; it keeps the checkpoint's names.
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.SiLU(), nn.Identity(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-norm self-attention + FFN: the text encoder and the local transformer."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_heads)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x, rope=None, cache=None, start: int = 0) -> torch.Tensor:
        h = self.norm_attn(x)
        attn = self.attn
        q, k, v = attn.heads(attn.q_proj(h)), attn.heads(attn.k_proj(h)), attn.heads(attn.v_proj(h))
        if rope is not None:
            q, k = _rotate(q, rope), _rotate(k, rope)
        if cache is not None:
            k, v = _append(cache, start, k, v)
        x = x + attn.attend(q, k, v)
        return x + self.ffn(self.norm_ffn(x))


class DecoderBlock(nn.Module):
    """Causal self-attention, cross-attention to the text, FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = Attention(d_model, n_heads)
        self.norm_cross = nn.LayerNorm(d_model)
        self.norm_context = nn.LayerNorm(d_model)
        self.cross_attn = Attention(d_model, n_heads)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def text_kv(self, text_states: torch.Tensor, rope: tuple) -> tuple:
        """Cross-attention K and V. They cannot change within an utterance, so
        they are computed once rather than on every frame."""
        ctx = self.norm_context(text_states)
        attn = self.cross_attn
        k = _rotate(_rms_norm(attn.heads(attn.k_proj(ctx))), rope)
        return k, attn.heads(attn.v_proj(ctx))

    def forward(self, x, rope, cache, start: int, text_kv: tuple,
                n_voice: int = 0, mask=None) -> torch.Tensor:
        h, attn = self.norm_self(x), self.self_attn
        q = _rotate(attn.heads(attn.q_proj(h)), rope)
        k = _rotate(attn.heads(attn.k_proj(h)), rope)
        k, v = _append(cache, start, k, attn.heads(attn.v_proj(h)))
        x = x + attn.attend(q, k, v, mask)

        h, attn = self.norm_cross(x), self.cross_attn
        q = _rotate(_rms_norm(attn.heads(attn.q_proj(h))), rope)
        cross = attn.attend(q, *text_kv)
        if n_voice:
            # Voice latents never read the text: a voice is the same voice
            # whatever it is about to say.
            cross[:, :n_voice] = 0
        x = x + cross
        return x + self.ffn(self.norm_ffn(x))


def _append(cache: torch.Tensor, start: int, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """Write K and V into a (2, B, H, S_max, d_head) cache at ``start``; return
    everything cached so far."""
    end = start + k.shape[2]
    cache[0, :, :, start:end] = k
    cache[1, :, :, start:end] = v
    return cache[0, :, :, :end], cache[1, :, :, :end]


class LocalTransformer(nn.Module):
    def __init__(self, d_model: int, n_layers: int, d_ff: int, n_depth: int):
        super().__init__()
        self.depth_embed = nn.Parameter(torch.empty(1, n_depth, d_model))
        self.blocks = nn.ModuleList(
            [Block(d_model, LOCAL_N_HEADS, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

    def step(self, x: torch.Tensor, depth: int, cache: torch.Tensor) -> torch.Tensor:
        """One channel: (B, d) in, (B, d) out."""
        x = x[:, None] + self.depth_embed[:, depth:depth + 1]
        for block, layer_cache in zip(self.blocks, cache):
            x = block(x, cache=layer_cache, start=depth)
        return self.ln_f(x)[:, 0]


class Backbone(nn.Module):
    """Module names match the tensor names in ``model.safetensors``."""

    def __init__(self, vocab_size: int, num_codebooks: int, codebook_size: int,
                 d_model: int, n_heads: int, n_layers: int, d_ff: int,
                 local_n_layers: int, local_d_ff: int):
        super().__init__()
        # One extra row per codebook: the padding id used in training.
        self.audio_embeddings = nn.ModuleList(
            [nn.Embedding(codebook_size + 1, d_model) for _ in range(num_codebooks)])
        # Also the output head of the control channel (tied weights).
        self.text_embed = nn.Embedding(vocab_size, d_model)
        self.text_blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.text_ln_f = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.local_transformer = LocalTransformer(
            d_model, local_n_layers, local_d_ff, num_codebooks + 1)
        self.audio_heads = nn.Parameter(torch.empty(num_codebooks, d_model, codebook_size))


def load_backbone(model_dir: str | Path, config: dict, device: torch.device) -> Backbone:
    """Build the network and load ``model.safetensors`` onto ``device``.

    The file also carries the voice encoder. Cloning runs that from its ONNX
    graph on every device, so its tensors are not loaded here.
    """
    from safetensors import safe_open

    prefix = "backbone."
    path = Path(model_dir) / TORCH_WEIGHTS_FILE
    # Always read through the CPU: safetensors' own device argument does not
    # cover every torch device.
    with safe_open(str(path), framework="pt") as f:
        state = {name[len(prefix):]: f.get_tensor(name)
                 for name in f.keys() if name.startswith(prefix)}  # noqa: SIM118

    n_local = len({name.split(".")[2] for name in state
                   if name.startswith("local_transformer.blocks.")})
    with torch.device("meta"):
        model = Backbone(
            vocab_size=int(config["vocab_size"]),
            num_codebooks=int(config["num_codebooks"]),
            codebook_size=int(config["codebook_size"]),
            d_model=int(config["d_model"]),
            n_heads=int(config["n_heads"]),
            n_layers=int(config["n_layers"]),
            d_ff=state["blocks.0.ffn.net.0.weight"].shape[0],
            local_n_layers=n_local,
            local_d_ff=state["local_transformer.blocks.0.ffn.net.0.weight"].shape[0],
        )
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


# ── sampling ─────────────────────────────────────────────────────────────────

def _sample(logits: torch.Tensor, u: torch.Tensor, temperature: float, topk: int,
            topp: float = 1.0) -> torch.Tensor:
    """(V,) logits and one uniform draw -> a 0-d index.

    Top-k, then top-p, then a walk along the CDF — the arithmetic of the ONNX
    graph, so one seed gives the same speech on both runtimes, up to rounding.
    """
    values, order = torch.topk(logits / max(temperature, 1e-4),
                               min(max(int(topk), 1), logits.shape[-1]))
    probs = values.softmax(-1)
    # Drop a rank once the mass before it already covers topp.
    drop = (probs.cumsum(-1) - probs) > min(max(topp, 1e-6), 1.0)
    cdf = values.masked_fill(drop, float("-inf")).softmax(-1).cumsum(-1)
    return order[(cdf > u.clamp(0.0, 0.999999)).to(torch.int32).argmax()]


# ── engine ───────────────────────────────────────────────────────────────────

class _Utterance:
    """What one utterance carries from frame to frame. It lives here and not on
    the engine, so concurrent requests can share a model."""

    def __init__(self, cache: torch.Tensor, local_cache: torch.Tensor,
                 seen: torch.Tensor, text_kv: list, length: int):
        self.cache = cache              # (n_layers, 2, B, H, S_max, d_head)
        self.local_cache = local_cache  # (local_n_layers, 2, B, H, K + 1, d_head)
        self.seen = seen                # (K, codebook_size): the penalty's history
        self.text_kv = text_kv          # per layer (K, V)
        self.length = length            # positions filled in ``cache``


class TorchEngine:
    """Args:
        model_dir: directory with ``model.safetensors``.
        config: the parsed ``config.json``.
        device: anything ``torch.device`` accepts.
    """

    def __init__(self, model_dir: str | Path, config: dict, device: str = "cuda"):
        self.device = torch.device(device)
        self.model = load_backbone(model_dir, config, self.device)
        self.num_codebooks = int(config["num_codebooks"])
        self.codebook_size = int(config["codebook_size"])
        self.d_model = int(config["d_model"])
        self.d_head = self.d_model // int(config["n_heads"])
        special = config["special_tokens"]
        # Order matters: index 0 is "continue", index 1 is "stop".
        self._control_ids = [int(special["<slot>"]), int(special["<eoa>"])]
        self._soa_id = int(special["<soa>"])

    @torch.inference_mode()
    def start(self, text_ids: np.ndarray, voice_emb: np.ndarray) -> tuple:
        """Encode (1, L) text ids and build the ``[voice | soa]`` prefix.

        ``voice_emb`` is (B, V, d): B=1, or B=2 = [conditional; unconditional]
        with CFG. Returns (hidden (B, d) that predicts frame 0, utterance state).
        """
        m = self.model
        voice = torch.tensor(voice_emb, dtype=torch.float32, device=self.device)
        batch, n_voice, _ = voice.shape

        ids = torch.tensor(text_ids, dtype=torch.long, device=self.device)
        rope = _rope(torch.arange(ids.shape[1], device=self.device), self.d_head)
        x = m.text_embed(ids)
        for block in m.text_blocks:
            x = block(x, rope)
        text_states = m.text_ln_f(x)
        # Both guidance branches read the same text, so K/V are only expanded.
        text_kv = [tuple(t.expand(batch, -1, -1, -1) for t in block.text_kv(text_states, rope))
                   for block in m.blocks]

        length = n_voice + 1
        n_heads = m.blocks[0].self_attn.n_heads
        cache = voice.new_empty(
            len(m.blocks), 2, batch, n_heads, length + _INITIAL_CACHE_FRAMES, self.d_head)
        local_cache = voice.new_empty(
            len(m.local_transformer.blocks), 2, batch, LOCAL_N_HEADS,
            self.num_codebooks + 1, self.d_model // LOCAL_N_HEADS)
        seen = torch.zeros(self.num_codebooks, self.codebook_size,
                           dtype=torch.bool, device=self.device)
        utterance = _Utterance(cache, local_cache, seen, text_kv, length)

        soa = m.text_embed.weight[self._soa_id].expand(batch, 1, -1)
        x = torch.cat([voice, soa], dim=1)
        # Voice latents see each other but not <soa>, which sees everything.
        mask = torch.ones(length, length, dtype=torch.bool, device=self.device)
        mask[:n_voice, n_voice:] = False
        rope = _rope(torch.arange(length, device=self.device), self.d_head)
        for block, layer_cache, kv in zip(m.blocks, cache, text_kv):
            x = block(x, rope, layer_cache, 0, kv, n_voice=n_voice, mask=mask)
        return m.ln_f(x[:, -1]), utterance

    @torch.inference_mode()
    def advance(self, codes: np.ndarray, utterance: _Utterance) -> torch.Tensor:
        """Append one (1, K) frame; returns the hidden (B, d) predicting the next."""
        m, start = self.model, utterance.length
        cache = utterance.cache
        if start == cache.shape[4]:
            cache = cache.new_empty(*cache.shape[:4], 2 * start, cache.shape[5])
            cache[:, :, :, :, :start] = utterance.cache
            utterance.cache = cache

        ids = torch.tensor(codes[0], dtype=torch.long, device=self.device)
        x = m.text_embed.weight[self._control_ids[0]] + sum(
            table.weight[ids[c]] for c, table in enumerate(m.audio_embeddings))
        x = x.expand(cache.shape[2], 1, -1)
        rope = _rope(torch.tensor([start], device=self.device), self.d_head)
        for block, layer_cache, kv in zip(m.blocks, cache, utterance.text_kv):
            x = block(x, rope, layer_cache, start, kv)
        utterance.length = start + 1
        return m.ln_f(x[:, 0])

    @torch.inference_mode()
    def decode_frame(self, hidden: torch.Tensor, utterance: _Utterance, forbid_eoa: bool,
                     text_temperature: float, text_topk: int,
                     audio_temperature: float, audio_topk: int, audio_topp: float,
                     audio_repetition_penalty: float, cfg_scale: float,
                     ctrl_random_u: np.ndarray, audio_random_u: np.ndarray) -> tuple:
        """Sample a frame. Returns (is_eoa, codes (1, K) int64).

        Everything is sampled on the device and read back once: a read per
        codebook would stall the GPU 16 times a frame.
        """
        m, local, cache = self.model, self.model.local_transformer, utterance.local_cache
        u = torch.tensor(np.concatenate([ctrl_random_u.reshape(-1), audio_random_u.reshape(-1)]),
                         dtype=torch.float32, device=self.device)

        h = local.step(hidden, 0, cache)
        # The stop decision is never guided: extrapolating a stop logit is how
        # CFG truncates an utterance or keeps it from ending.
        control = m.text_embed.weight[self._control_ids] @ h[0]
        out = [_sample(control, u[0], text_temperature, text_topk)]

        x = m.text_embed.weight[self._control_ids[0]].expand_as(hidden)
        for c in range(self.num_codebooks):
            logits = local.step(x, c + 1, cache) @ m.audio_heads[c]
            # With one row (no CFG) the difference is zero.
            logits = logits[0] + (cfg_scale - 1.0) * (logits[0] - logits[-1])
            penalized = torch.where(logits < 0, logits * audio_repetition_penalty,
                                    logits / audio_repetition_penalty)
            logits = torch.where(utterance.seen[c], penalized, logits)
            code = _sample(logits, u[c + 1], audio_temperature, audio_topk, audio_topp)
            utterance.seen[c, code] = True
            out.append(code)
            x = m.audio_embeddings[c].weight[code].expand_as(hidden)

        is_eoa, *codes = torch.stack(out).tolist()
        return bool(is_eoa) and not forbid_eoa, np.array([codes], dtype=np.int64)

