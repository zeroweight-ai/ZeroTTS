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

Per frame, on a CUDA GPU, the engine does not run these modules op by op: see
the comment above :class:`_Slot`. The frame's work is captured as CUDA graphs,
and with Triton available it runs on the fused kernels in
zerotts.torch_kernels; elsewhere (the CPU, Apple GPUs) the same code runs
eagerly. The modules themselves build the prefix once per utterance.

torch is an optional dependency (``pip install "zerotts[torch]"``), so nothing
else in the package imports this module at import time.
"""

from __future__ import annotations

import contextlib
import os
import threading
import weakref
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
# Smallest cache or text capacity a slot allocates, in positions or tokens.
_MIN_CACHE_POSITIONS = 64
_MIN_TEXT_CAPACITY = 128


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

    The file also carries the voice encoder, which cloning loads separately
    (zerotts.torch_cloning), so its tensors are not loaded here.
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

def _sample(logits: torch.Tensor, u: torch.Tensor, temperature: torch.Tensor, topk: int,
            topp: torch.Tensor | None = None) -> torch.Tensor:
    """(V,) logits and one uniform draw -> a (1,) index.

    Top-k, then top-p, then a walk along the CDF — the arithmetic of the ONNX
    graph, so one seed gives the same speech on both runtimes, up to rounding.
    ``temperature`` and ``topp`` are 0-d device tensors and ``topk`` a Python
    int, so a CUDA graph captured once serves any temperature and top-p, and
    nothing here reads a value back to the host.
    """
    values, order = torch.topk(logits / temperature.clamp_min(1e-4),
                               min(max(int(topk), 1), logits.shape[-1]))
    probs = values.softmax(-1)
    # Drop a rank once the mass before it already covers topp.
    limit = 1.0 if topp is None else topp.clamp(1e-6, 1.0)
    drop = (probs.cumsum(-1) - probs) > limit
    cdf = values.masked_fill(drop, float("-inf")).softmax(-1).cumsum(-1)
    rank = (cdf > u.clamp(0.0, 0.999999)).to(torch.int32).argmax().view(1)
    return order.index_select(0, rank)


# ── engine ───────────────────────────────────────────────────────────────────
#
# Per frame the synthesis loop asks for two things: decode a frame from the
# global hidden state (17 steps of the local transformer and 17 draws), and
# advance the global transformer by the frame it got. At batch 1 both are a
# long chain of tiny kernels, so the GPU is idle most of the time unless the
# launches themselves go away. They do: each of the two is captured once as a
# CUDA graph and replayed every frame, which needs every tensor it touches to
# keep its address and shape. Hence a `_Slot` of fixed buffers per utterance
# in flight, a self-attention cache read through a mask instead of sliced to
# its length, text keys and values padded to a capacity, and the sampling
# options passed as device tensors. A frame costs two graph launches and one
# read of 17 integers back to the host.

# Positions of the per-frame scalars in `_Slot.params`; the first K + 1 are the
# uniform draws, control first.
_P_TEXT_TEMPERATURE, _P_AUDIO_TEMPERATURE, _P_AUDIO_TOPP, _P_REPETITION, _P_CFG = range(5)


def _capacity(needed: int, at_least: int) -> int:
    """The next power of two >= needed, and >= at_least."""
    return max(at_least, 1 << max(needed - 1, 0).bit_length())


class _Weights:
    """The weights in the layout the per-frame path wants: Q, K and V fused
    into one matrix (one GEMV instead of three), embeddings stacked so a whole
    frame is gathered in one call."""

    def __init__(self, m: Backbone, control_ids: list, kernels: bool):
        def qkv(attn):
            fused = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight])
            # The modules, which still build the prefix, keep views into it
            # rather than a second copy.
            for i, proj in enumerate((attn.q_proj, attn.k_proj, attn.v_proj)):
                proj.weight = nn.Parameter(fused[i * len(fused) // 3:(i + 1) * len(fused) // 3],
                                           requires_grad=False)
            return fused

        self.local = [(b.norm_attn, qkv(b.attn), b.attn.out_proj.weight, b.norm_ffn,
                       b.ffn.net[0], b.ffn.net[3]) for b in m.local_transformer.blocks]
        self.local_ln_f = m.local_transformer.ln_f
        self.depth_embed = m.local_transformer.depth_embed[0]
        self.blocks = [(b.norm_self, qkv(b.self_attn), b.self_attn.out_proj.weight,
                        b.norm_cross, b.cross_attn.q_proj.weight, b.cross_attn.out_proj.weight,
                        b.norm_ffn, b.ffn.net[0], b.ffn.net[3]) for b in m.blocks]
        self.ln_f = m.ln_f
        self.control = m.text_embed.weight[control_ids].contiguous()  # (2, d)
        self.slot_embed = m.text_embed.weight[control_ids[0]]  # "continue" = <slot>
        self.audio_embed = torch.stack([e.weight for e in m.audio_embeddings])  # (K, V+1, d)
        self.audio_embed_flat = self.audio_embed.flatten(0, 1)
        self.audio_heads = m.audio_heads  # (K, d, V)
        # For the kernels: heads as (K, V, d), and each channel's input after
        # the depth embedding is added. Channel 1's never varies: it follows
        # the stop decision, whatever was decided.
        if kernels:
            self.audio_heads_t = m.audio_heads.transpose(1, 2).contiguous()
            self.after_control = self.slot_embed + self.depth_embed[1]


class _Slot:
    """Fixed buffers for one utterance at a time, and the CUDA graphs bound to
    them. Slots are pooled by guidance batch and reused across utterances; two
    utterances in flight at once (a server) hold two slots."""

    def __init__(self, engine: TorchEngine, batch: int):
        e, dev = engine, engine.device
        self.batch = batch
        K = e.num_codebooks
        self.local_cache = torch.zeros(
            e.n_local, 2, batch, LOCAL_N_HEADS, K + 1, e.d_model // LOCAL_N_HEADS, device=dev)
        self.seen = torch.zeros(K, e.codebook_size, dtype=torch.bool, device=dev)
        self.hidden = torch.zeros(batch, e.d_model, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.codes = torch.zeros(K + 1, dtype=torch.long, device=dev)  # control, then K codes
        self.draws = torch.zeros(K + 1, device=dev)
        self.params = torch.zeros(5, device=dev)
        # Staging for the two small copies per frame. Pinned, so neither copy
        # waits for the GPU to drain.
        pin = dev.type == "cuda"
        self.host_in = torch.zeros(K + 1 + 5, pin_memory=pin)
        self.host_codes = torch.zeros(K, dtype=torch.long, pin_memory=pin)
        self.host_out = torch.zeros(K + 1, dtype=torch.long, pin_memory=pin)
        self.last_codes: np.ndarray | None = None
        # (n_layers, 2, B, H, S, d_head), zero-filled: a masked position is
        # multiplied by an exact 0, which only stays 0 for a finite value.
        self.cache: torch.Tensor | None = None
        self.text_kv: torch.Tensor | None = None
        self.text_valid: torch.Tensor | None = None
        self.graphs: dict = {}
        if engine.kernels is not None:
            d = e.d_model
            self.text_len = torch.zeros(1, dtype=torch.long, device=dev)
            self.x = torch.zeros(batch, d, device=dev)
            self.qkv = torch.zeros(batch, 3 * d, device=dev)
            self.q = torch.zeros(batch, d, device=dev)
            self.attn = torch.zeros(batch, d, device=dev)
            self.ffn = torch.zeros(batch, e.max_ffn, device=dev)
            self.logits = torch.zeros(batch, e.codebook_size, device=dev)
            self.control_logits = torch.zeros(batch, 2, device=dev)
            self.scratch = engine.kernels.self_attention_scratch(batch, e.n_heads, e.d_head, dev)

    def ensure(self, engine: TorchEngine, frames: int, text_length: int) -> None:
        """Make room for ``frames`` positions and ``text_length`` text tokens."""
        e, dev = engine, engine.device
        if self.cache is None or self.cache.shape[4] < frames:
            old = self.cache
            n = _capacity(frames, _MIN_CACHE_POSITIONS)
            self.cache = torch.zeros(e.n_layers, 2, self.batch, e.n_heads, n, e.d_head, device=dev)
            if old is not None:
                self.cache[:, :, :, :, :old.shape[4]] = old
            self.positions = torch.arange(n, device=dev)
            self.graphs.clear()
        if self.text_kv is None or self.text_kv.shape[4] < text_length:
            n = _capacity(text_length, _MIN_TEXT_CAPACITY)
            self.text_kv = torch.zeros(
                e.n_layers, 2, self.batch, e.n_heads, n, e.d_head, device=dev)
            self.text_valid = torch.zeros(1, 1, 1, n, dtype=torch.bool, device=dev)
            self.text_positions = torch.arange(n, device=dev)
            self.graphs.clear()


class _Utterance:
    """What one utterance carries from frame to frame: a slot, and how far it
    has got. It hands the slot back when it is dropped."""

    def __init__(self, slot: _Slot, length: int, release):
        self.slot = slot
        self.length = length  # positions filled in the slot's cache
        self._finalizer = weakref.finalize(self, release, slot)


class TorchEngine:
    """Args:
        model_dir: directory with ``model.safetensors``.
        config: the parsed ``config.json``.
        device: anything ``torch.device`` accepts. CUDA graphs are used on a
            CUDA device; elsewhere the same code runs eagerly.
    """

    def __init__(self, model_dir: str | Path, config: dict, device: str = "cuda"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with self._on_device():
            self._load(model_dir, config)

    def _on_device(self):
        """Graph capture and Triton launch on the CURRENT CUDA device, not on
        the tensors', so every call runs with this engine's device current."""
        if self.device.type == "cuda":
            return torch.cuda.device(self.device)
        return contextlib.nullcontext()

    def _load(self, model_dir: str | Path, config: dict) -> None:
        self.model = load_backbone(model_dir, config, self.device)
        self.num_codebooks = int(config["num_codebooks"])
        self.codebook_size = int(config["codebook_size"])
        self.d_model = int(config["d_model"])
        self.n_heads = int(config["n_heads"])
        self.n_layers = len(self.model.blocks)
        self.n_local = len(self.model.local_transformer.blocks)
        self.d_head = self.d_model // self.n_heads
        special = config["special_tokens"]
        # Order matters: index 0 is "continue", index 1 is "stop".
        self._control_ids = [int(special["<slot>"]), int(special["<eoa>"])]
        self._soa_id = int(special["<soa>"])

        self.max_ffn = max(b.ffn.net[0].weight.shape[0]
                           for b in [*self.model.blocks, *self.model.local_transformer.blocks])
        self.kernels = _load_kernels(self.device)
        self.w = _Weights(self.model, self._control_ids, kernels=self.kernels is not None)
        half = torch.arange(self.d_head // 2, device=self.device, dtype=torch.float32)
        self._freqs = torch.exp(-np.log(10_000.0) * half * 2.0 / self.d_head)
        self._codebook_offsets = torch.arange(
            self.num_codebooks, device=self.device) * (self.codebook_size + 1)

        self.use_cuda_graphs = self.device.type == "cuda"
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graphs else None
        self._free: dict = {}  # batch -> idle slots
        # One utterance's step at a time: slots keep concurrent requests apart,
        # this keeps their launches (and graph captures) from interleaving.
        self._lock = threading.RLock()

    # ── slots ────────────────────────────────────────────────────────────────

    def _acquire(self, batch: int) -> _Slot:
        with self._lock:
            idle = self._free.setdefault(batch, [])
            return idle.pop() if idle else _Slot(self, batch)

    def _release(self, slot: _Slot) -> None:
        with self._lock:
            self._free.setdefault(slot.batch, []).append(slot)

    def _run(self, slot: _Slot, key, body) -> None:
        """Run ``body`` on the slot's buffers: by replaying its CUDA graph, or
        eagerly, capturing the graph afterwards so the next call replays it.

        The eager run is the call's real work and doubles as the warm-up a
        capture needs; the capture itself executes nothing.
        """
        graph = slot.graphs.get(key)
        if graph is not None:
            graph.replay()
            return
        body()
        if self.use_cuda_graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool):
                body()
            slot.graphs[key] = graph

    # ── the three calls the synthesis loop makes ─────────────────────────────

    @torch.inference_mode()
    def start(self, text_ids: np.ndarray, voice_emb: np.ndarray) -> tuple:
        """Encode (1, L) text ids and build the ``[voice | soa]`` prefix.

        ``voice_emb`` is (B, V, d): B=1, or B=2 = [conditional; unconditional]
        with CFG. Returns (hidden (B, d) that predicts frame 0, utterance state).
        """
        with self._lock, self._on_device():
            return self._start(text_ids, voice_emb)

    def _start(self, text_ids: np.ndarray, voice_emb: np.ndarray) -> tuple:
        m = self.model
        voice = torch.tensor(voice_emb, dtype=torch.float32, device=self.device)
        batch, n_voice, _ = voice.shape
        n_text = text_ids.shape[1]
        length = n_voice + 1

        slot = self._acquire(batch)
        utterance = _Utterance(slot, length, self._release)
        slot.ensure(self, length + _INITIAL_CACHE_FRAMES, n_text)

        ids = torch.tensor(text_ids, dtype=torch.long, device=self.device)
        rope = _rope(torch.arange(n_text, device=self.device), self.d_head)
        x = m.text_embed(ids)
        for block in m.text_blocks:
            x = block(x, rope)
        text_states = m.text_ln_f(x)
        # Both guidance branches read the same text, so K/V are only expanded.
        text_kv = [tuple(t.expand(batch, -1, -1, -1) for t in block.text_kv(text_states, rope))
                   for block in m.blocks]
        for layer, (k, v) in zip(slot.text_kv, text_kv):
            layer[0, :, :, :n_text] = k
            layer[1, :, :, :n_text] = v
        slot.text_valid.copy_((slot.text_positions < n_text).view(1, 1, 1, -1))
        if self.kernels is not None:
            slot.text_len.fill_(n_text)
        slot.seen.zero_()
        slot.pos.fill_(length)
        slot.last_codes = None

        soa = m.text_embed.weight[self._soa_id].expand(batch, 1, -1)
        x = torch.cat([voice, soa], dim=1)
        # Voice latents see each other but not <soa>, which sees everything.
        mask = torch.ones(length, length, dtype=torch.bool, device=self.device)
        mask[:n_voice, n_voice:] = False
        rope = _rope(torch.arange(length, device=self.device), self.d_head)
        for block, layer_cache, kv in zip(m.blocks, slot.cache, text_kv):
            x = block(x, rope, layer_cache, 0, kv, n_voice=n_voice, mask=mask)
        slot.hidden.copy_(m.ln_f(x[:, -1]))
        return slot.hidden, utterance

    @torch.inference_mode()
    def advance(self, codes: np.ndarray, utterance: _Utterance) -> torch.Tensor:
        """Append one (1, K) frame; returns the hidden (B, d) predicting the next."""
        with self._lock, self._on_device():
            slot = utterance.slot
            if utterance.length >= slot.cache.shape[4]:
                slot.ensure(self, 2 * utterance.length, 0)
            codes = np.asarray(codes).reshape(-1)
            # Normally these are the codes the last decode_frame left on the
            # device; only codes from elsewhere need copying over.
            if slot.last_codes is None or not np.array_equal(codes, slot.last_codes):
                if self.device.type == "cuda":
                    # The staging buffer may still be feeding the last copy.
                    torch.cuda.current_stream(self.device).synchronize()
                slot.host_codes.numpy()[:] = codes
                slot.codes[1:].copy_(slot.host_codes, non_blocking=True)
            advance = self._advance_kernels if self.kernels is not None else self._advance
            self._run(slot, "advance", lambda: advance(slot))
            utterance.length += 1
            slot.last_codes = None
            return slot.hidden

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
        with self._lock, self._on_device():
            slot, K = utterance.slot, self.num_codebooks
            host = slot.host_in.numpy()
            host[0] = ctrl_random_u.reshape(-1)[0]
            host[1:K + 1] = audio_random_u.reshape(-1)
            host[K + 1:] = (text_temperature, audio_temperature, audio_topp,
                            audio_repetition_penalty, cfg_scale)
            slot.draws.copy_(slot.host_in[:K + 1], non_blocking=True)
            slot.params.copy_(slot.host_in[K + 1:], non_blocking=True)
            if hidden is not slot.hidden:
                slot.hidden.copy_(torch.as_tensor(hidden, device=self.device))
            text_topk, audio_topk = int(text_topk), int(audio_topk)
            decode = self._decode_kernels if self.kernels is not None else self._decode
            self._run(slot, ("decode", text_topk, audio_topk),
                      lambda: decode(slot, text_topk, audio_topk))
            slot.host_out.copy_(slot.codes, non_blocking=self.device.type == "cuda")
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            is_eoa, *codes = slot.host_out.tolist()
            slot.last_codes = np.array(codes, dtype=np.int64)
            return bool(is_eoa) and not forbid_eoa, slot.last_codes[None, :].copy()

    # ── what the graphs run ──────────────────────────────────────────────────

    def _local_step(self, x: torch.Tensor, depth: int, cache: torch.Tensor) -> torch.Tensor:
        """One channel of the local transformer: (B, d) in, (B, d) out."""
        B, d = x.shape
        x = x + self.w.depth_embed[depth]
        for (norm1, qkv, out, norm2, ff1, ff2), layer_cache in zip(self.w.local, cache):
            q, k, v = F.linear(norm1(x), qkv).view(B, 3, LOCAL_N_HEADS, 1, -1).unbind(1)
            layer_cache[0, :, :, depth:depth + 1] = k
            layer_cache[1, :, :, depth:depth + 1] = v
            attn = F.scaled_dot_product_attention(
                q, layer_cache[0, :, :, :depth + 1], layer_cache[1, :, :, :depth + 1])
            x = x + F.linear(attn.reshape(B, d), out)
            x = x + ff2(F.silu(ff1(norm2(x))))
        return self.w.local_ln_f(x)

    def _decode(self, slot: _Slot, text_topk: int, audio_topk: int) -> None:
        w, p, u = self.w, slot.params, slot.draws
        hidden, cache = slot.hidden, slot.local_cache
        h = self._local_step(hidden, 0, cache)
        # The stop decision is never guided: extrapolating a stop logit is how
        # CFG truncates an utterance or keeps it from ending.
        control = w.control @ h[0]
        slot.codes[:1] = _sample(control, u[0], p[_P_TEXT_TEMPERATURE], text_topk)

        x = w.slot_embed.expand_as(hidden)
        temperature, topp = p[_P_AUDIO_TEMPERATURE], p[_P_AUDIO_TOPP]
        penalty, guidance = p[_P_REPETITION], p[_P_CFG] - 1.0
        for c in range(self.num_codebooks):
            logits = self._local_step(x, c + 1, cache) @ w.audio_heads[c]
            # With one row (no CFG) the difference is zero.
            logits = logits[0] + guidance * (logits[0] - logits[-1])
            penalized = torch.where(logits < 0, logits * penalty, logits / penalty)
            logits = torch.where(slot.seen[c], penalized, logits)
            code = _sample(logits, u[c + 1], temperature, audio_topk, topp)
            slot.seen[c].index_fill_(0, code, True)
            slot.codes[c + 1:c + 2] = code
            x = w.audio_embed[c].index_select(0, code).expand_as(hidden)

    def _advance(self, slot: _Slot) -> None:
        w, B, pos = self.w, slot.batch, slot.pos
        x = w.slot_embed + w.audio_embed_flat.index_select(
            0, slot.codes[1:] + self._codebook_offsets).sum(0)
        x = x.expand(B, 1, -1)
        angles = pos.to(torch.float32)[:, None] * self._freqs
        rope = angles.cos(), angles.sin()
        self_mask = (slot.positions <= pos).view(1, 1, 1, -1)
        for (norm_self, qkv, out, norm_cross, cross_q, cross_out, norm_ffn, ff1, ff2), \
                layer_cache, (text_k, text_v) in zip(w.blocks, slot.cache, slot.text_kv):
            q, k, v = F.linear(norm_self(x), qkv).view(B, 1, 3, self.n_heads, -1).unbind(2)
            q, k, v = (_rotate(q.transpose(1, 2), rope), _rotate(k.transpose(1, 2), rope),
                       v.transpose(1, 2))
            layer_cache[0].index_copy_(2, pos, k)
            layer_cache[1].index_copy_(2, pos, v)
            attn = F.scaled_dot_product_attention(q, layer_cache[0], layer_cache[1], self_mask)
            x = x + F.linear(attn.transpose(1, 2).flatten(2), out)

            q = F.linear(norm_cross(x), cross_q).view(B, 1, self.n_heads, -1).transpose(1, 2)
            q = _rotate(_rms_norm(q), rope)
            attn = F.scaled_dot_product_attention(q, text_k, text_v, slot.text_valid)
            x = x + F.linear(attn.transpose(1, 2).flatten(2), cross_out)
            x = x + ff2(F.silu(ff1(norm_ffn(x))))
        slot.hidden.copy_(w.ln_f(x[:, 0]))
        pos.add_(1)

    # ── the same, in Triton kernels (zerotts.torch_kernels) ──────────────────

    def _local_layers_kernels(self, slot: _Slot, depth: int) -> None:
        """The local transformer's layers on ``slot.x``, in place."""
        k, x = self.kernels, slot.x
        for (norm1, qkv, out, norm2, ff1, ff2), layer_cache in zip(self.w.local, slot.local_cache):
            ffn = slot.ffn[:, :ff1.weight.shape[0]]
            k.gemv(x, qkv, slot.qkv, ln=norm1)
            k.local_attention(slot.qkv, layer_cache, depth, slot.attn, LOCAL_N_HEADS)
            k.gemv(slot.attn, out, x, residual=x)
            k.gemv(x, ff1.weight, ffn, bias=ff1.bias, ln=norm2, silu=True)
            k.gemv(ffn, ff2.weight, x, bias=ff2.bias, residual=x)

    def _decode_kernels(self, slot: _Slot, text_topk: int, audio_topk: int) -> None:
        k, w, x = self.kernels, self.w, slot.x
        torch.add(slot.hidden, w.depth_embed[0], out=x)
        self._local_layers_kernels(slot, 0)
        k.gemv(x, w.control, slot.control_logits, ln=w.local_ln_f)
        k.sample(slot.control_logits, slot.draws, slot.params, slot.codes, 0, text_topk)
        x.copy_(w.after_control.expand_as(x))
        for c in range(self.num_codebooks):
            self._local_layers_kernels(slot, c + 1)
            k.gemv(x, w.audio_heads_t[c], slot.logits, ln=w.local_ln_f)
            last = c == self.num_codebooks - 1
            k.sample(slot.logits, slot.draws, slot.params, slot.codes, c + 1, audio_topk,
                     seen=slot.seen[c],
                     embed=None if last else w.audio_embed[c],
                     add=None if last else w.depth_embed[c + 2], x=x)

    def _advance_kernels(self, slot: _Slot) -> None:
        k, w, x = self.kernels, self.w, slot.x
        k.embed_frame(slot.codes[1:], w.audio_embed, w.slot_embed, x)
        for (norm_self, qkv, out, norm_cross, cross_q, cross_out, norm_ffn, ff1, ff2), \
                layer_cache, text_kv in zip(w.blocks, slot.cache, slot.text_kv):
            ffn = slot.ffn[:, :ff1.weight.shape[0]]
            k.gemv(x, qkv, slot.qkv, ln=norm_self)
            k.self_attention(slot.qkv, layer_cache, slot.pos, self._freqs, slot.attn, slot.scratch)
            k.gemv(slot.attn, out, x, residual=x)
            k.gemv(x, cross_q, slot.q, ln=norm_cross)
            k.cross_attention(slot.q, text_kv, slot.text_len, slot.pos, self._freqs, slot.attn)
            k.gemv(slot.attn, cross_out, x, residual=x)
            k.gemv(x, ff1.weight, ffn, bias=ff1.bias, ln=norm_ffn, silu=True)
            k.gemv(ffn, ff2.weight, x, bias=ff2.bias, residual=x)
        slot.hidden.copy_(w.ln_f(x))
        slot.pos.add_(1)


def _load_kernels(device: torch.device):
    """zerotts.torch_kernels on a CUDA device with Triton, else None (the
    PyTorch path). ``ZEROTTS_TRITON=0`` turns them off."""
    if device.type != "cuda" or os.environ.get("ZEROTTS_TRITON", "1") == "0":
        return None
    try:
        from . import torch_kernels
    except ImportError:
        return None
    return torch_kernels


def kernels_available(device: str | torch.device = "cuda") -> bool:
    """Whether a frame on ``device`` runs on the Triton kernels."""
    return _load_kernels(torch.device(device)) is not None
