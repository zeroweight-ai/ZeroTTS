"""Batched synthesis on a torch device: many utterances per CUDA graph replay.

zerotts.torch_backend runs one utterance per graph. At batch 1 a frame is a
chain of matrix-VECTOR products, and however well they are fused the GPU is
mostly waiting on memory: the weights are read once per frame to produce one
frame. Running B utterances side by side reads the same weights once for B
frames, and the products become small matrix-matrix ones that cuBLAS runs at a
fraction of the per-row cost — that is where batched throughput comes from.

:class:`BatchEngine` keeps ``batch`` slots. Every frame, one CUDA graph runs
the whole step for all of them: the local transformer's 17 channels with
their sampling (control, then the K codebooks, each with its repetition
penalty) and the global transformer's advance by the frame just sampled. Rows
are independent utterances — each has its own position, text, voice and
repetition history — so a row that finishes is refilled with the next queued
utterance at once (continuous batching) instead of idling until the longest
utterance in a fixed batch is done.

The arithmetic is the single-utterance path's (zerotts.torch_backend), with
the uniform draws taken from torch's CUDA generator rather than numpy: the
same model and sampling, but not the same samples for a given numpy seed.
Classifier-free guidance (``cfg_scale > 1``) is not batched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .torch_backend import LOCAL_N_HEADS, TorchEngine, _capacity, _rms_norm, _rotate

_MIN_CACHE = 128       # self-attention positions allocated up front; doubled as needed
_MIN_TEXT = 128        # text tokens allocated up front; doubled as needed


def _rope_rows(pos: torch.Tensor, freqs: torch.Tensor) -> tuple:
    """(cos, sin), each (B, 1, 1, d_head / 2): one position per row."""
    angles = pos.to(torch.float32)[:, None] * freqs
    return angles.cos()[:, None, None], angles.sin()[:, None, None]


def _sample_rows(logits: torch.Tensor, u: torch.Tensor, temperature: torch.Tensor,
                 topk: int, topp: torch.Tensor | None = None) -> torch.Tensor:
    """(B, V) logits and (B,) uniform draws -> (B,) indices.

    Row by row the arithmetic of ``torch_backend._sample``: top-k, then top-p,
    then a walk along the CDF."""
    values, order = torch.topk(logits / temperature.clamp_min(1e-4),
                               min(max(int(topk), 1), logits.shape[-1]), dim=-1)
    probs = values.softmax(-1)
    if topp is not None:
        drop = (probs.cumsum(-1) - probs) > topp.clamp(1e-6, 1.0)
        values = values.masked_fill(drop, float("-inf"))
    cdf = values.softmax(-1).cumsum(-1)
    rank = (cdf > u.clamp(0.0, 0.999999)[:, None]).to(torch.int32).argmax(-1, keepdim=True)
    return order.gather(1, rank).squeeze(1)


@dataclass
class _Request:
    index: int
    text_ids: np.ndarray       # (L,) int64
    voice_emb: np.ndarray      # (1, n_voice, d)
    frames: list = field(default_factory=list)
    tail_left: int | None = None


class BatchEngine:
    """``batch`` slots over a loaded :class:`TorchEngine` (sharing its weights).

    Args:
        engine: the single-utterance engine whose model and weights to use.
        batch: number of utterances generated side by side.
    """

    def __init__(self, engine: TorchEngine, batch: int):
        self.e = engine
        self.batch = batch
        e, dev, B = engine, engine.device, batch
        self.device = dev
        self.K, self.V, self.d = e.num_codebooks, e.codebook_size, e.d_model
        self.n_prefix = None  # n_voice + 1, set by the first prefill
        with e._on_device():
            self.hidden = torch.zeros(B, self.d, device=dev)
            self.pos = torch.zeros(B, dtype=torch.long, device=dev)
            self.active = torch.zeros(B, dtype=torch.bool, device=dev)
            self.seen = torch.zeros(B, self.K, self.V, dtype=torch.bool, device=dev)
            self.codes = torch.zeros(B, self.K + 1, dtype=torch.long, device=dev)
            self.u = torch.zeros(B, self.K + 1, device=dev)
            self.params = torch.zeros(4, device=dev)  # text temp, audio temp, top-p, penalty
            self.local_cache = torch.zeros(
                e.n_local, 2, B, LOCAL_N_HEADS, self.K + 1, self.d // LOCAL_N_HEADS, device=dev)
            self.arange_b = torch.arange(B, device=dev)
            pin = dev.type == "cuda"
            self.host_codes = torch.zeros(B, self.K + 1, dtype=torch.long, pin_memory=pin)
            self.host_active = torch.zeros(B, dtype=torch.bool, pin_memory=pin)
            self.host_params = torch.zeros(4, pin_memory=pin)
        # Triton kernels for attention, sampling and embedding (CUDA with Triton);
        # the matrix products stay cuBLAS GEMMs either way.
        self.kern = None
        if engine.kernels is not None:
            from . import torch_batch_kernels as kern

            self.kern = kern
            d = self.d
            with e._on_device():
                self.text_len = torch.zeros(B, dtype=torch.long, device=dev)
                self.x = torch.zeros(B, d, device=dev)
                self.qkv = torch.zeros(B, 3 * d, device=dev)
                self.q = torch.zeros(B, d, device=dev)
                self.attn = torch.zeros(B, d, device=dev)
                self.ffn = torch.zeros(B, e.max_ffn, device=dev)
                self.logits = torch.zeros(B, self.V, device=dev)
                self.control_logits = torch.zeros(B, 2, device=dev)
                self.scratch = kern.self_attention_scratch(B, e.n_heads, e.d_head, dev)
        self.cache = None       # (n_layers, 2, B, H, S, d_head)
        self.text_kv = None     # (n_layers, 2, B, H, T, d_head)
        self.text_valid = None  # (B, 1, 1, T)
        self.graphs: dict = {}
        self._pool = torch.cuda.graph_pool_handle() if dev.type == "cuda" else None

    # ── buffers ──────────────────────────────────────────────────────────────

    def _drop_graphs(self) -> None:
        """Forget the captured graphs (their buffers are being replaced). The
        memory pool goes with them: once every graph in a private pool is gone
        the allocator releases it, and capturing into the old handle again trips
        an internal assert — so later captures get a fresh pool."""
        self.graphs.clear()
        if self.device.type == "cuda":
            self._pool = torch.cuda.graph_pool_handle()

    def _ensure(self, positions: int, text_length: int) -> None:
        e, dev, B = self.e, self.device, self.batch
        if self.cache is None or self.cache.shape[4] < positions:
            old = self.cache
            n = _capacity(positions, _MIN_CACHE)
            self.cache = torch.zeros(e.n_layers, 2, B, e.n_heads, n, e.d_head, device=dev)
            if old is not None:
                self.cache[..., :old.shape[4], :] = old
            self.positions = torch.arange(n, device=dev)
            self._drop_graphs()
        if self.text_kv is None or self.text_kv.shape[4] < text_length:
            old_kv, old_valid = self.text_kv, self.text_valid
            n = _capacity(text_length, _MIN_TEXT)
            self.text_kv = torch.zeros(e.n_layers, 2, B, e.n_heads, n, e.d_head, device=dev)
            self.text_valid = torch.zeros(B, 1, 1, n, dtype=torch.bool, device=dev)
            # A row that has never held an utterance still runs every frame; one
            # valid key keeps its attention finite. A NaN left in a row's cache
            # would survive the masking once a real utterance takes the row.
            self.text_valid[..., 0] = True
            if old_kv is not None:
                self.text_kv[..., :old_kv.shape[4], :] = old_kv
                self.text_valid[..., :old_valid.shape[3]] = old_valid
            self.text_positions = torch.arange(n, device=dev)
            self._drop_graphs()

    # ── prefill: text encoder + [voice | soa], for a group of rows ───────────

    def _prefill(self, rows: list, requests: list) -> None:
        e, m, dev = self.e, self.e.model, self.device
        G = len(rows)
        lens = [len(r.text_ids) for r in requests]
        L = max(lens)
        voice = torch.tensor(np.concatenate([r.voice_emb for r in requests]),
                             dtype=torch.float32, device=dev)
        n_voice = voice.shape[1]
        n_prefix = n_voice + 1
        if self.n_prefix is None:
            self.n_prefix = n_prefix
        elif n_prefix != self.n_prefix:
            raise ValueError("every voice in a batch must have the same number of latents")
        self._ensure(max(int(self.pos.max()) + 2, n_prefix + 2), L)

        ids = torch.zeros(G, L, dtype=torch.long, device=dev)
        for i, r in enumerate(requests):
            ids[i, :lens[i]] = torch.from_numpy(r.text_ids)
        length_t = torch.tensor(lens, device=dev)
        # (G, 1, 1, L): padded tokens are not keys.
        key_valid = (torch.arange(L, device=dev)[None] < length_t[:, None])[:, None, None]
        idx = torch.tensor(rows, device=dev)

        # The bidirectional text encoder, padded rows masked out as keys.
        rope = _rope_full(L, e.d_head, dev)
        x = m.text_embed(ids)
        for block in m.text_blocks:
            h, attn = block.norm_attn(x), block.attn
            q = _rotate(attn.heads(attn.q_proj(h)), rope)
            k = _rotate(attn.heads(attn.k_proj(h)), rope)
            x = x + attn.attend(q, k, attn.heads(attn.v_proj(h)), key_valid)
            x = x + block.ffn(block.norm_ffn(x))
        text_states = m.text_ln_f(x)

        T = self.text_kv.shape[4]
        valid_full = (self.text_positions[None] < length_t[:, None])[:, None, None]  # (G,1,1,T)
        self.text_valid[idx] = valid_full
        if self.kern is not None:
            self.text_len[idx] = length_t
        text_kv = []
        for layer, block in zip(self.text_kv, m.blocks):
            k, v = block.text_kv(text_states, rope)  # (G, H, L, d_head)
            pad = (0, 0, 0, T - L)
            layer[0, idx] = F.pad(k, pad)
            layer[1, idx] = F.pad(v, pad)
            text_kv.append((k, v))

        # [voice | soa] through the global transformer: voice latents see each
        # other but not <soa>; they never read the text.
        soa = m.text_embed.weight[e._soa_id].expand(G, 1, -1)
        x = torch.cat([voice, soa], dim=1)
        mask = torch.ones(n_prefix, n_prefix, dtype=torch.bool, device=dev)
        mask[:n_voice, n_voice:] = False
        rope = _rope_full(n_prefix, e.d_head, dev)
        for li, (block, (tk, tv)) in enumerate(zip(m.blocks, text_kv)):
            h, attn = block.norm_self(x), block.self_attn
            q = _rotate(attn.heads(attn.q_proj(h)), rope)
            k = _rotate(attn.heads(attn.k_proj(h)), rope)
            v = attn.heads(attn.v_proj(h))
            self.cache[li, 0, idx, :, :n_prefix] = k
            self.cache[li, 1, idx, :, :n_prefix] = v
            x = x + attn.attend(q, k, v, mask)
            h, attn = block.norm_cross(x), block.cross_attn
            q = _rotate(_rms_norm(attn.heads(attn.q_proj(h))), rope)
            cross = attn.attend(q, tk, tv, key_valid)
            cross[:, :n_voice] = 0
            x = x + cross
            x = x + block.ffn(block.norm_ffn(x))
        self.hidden[idx] = m.ln_f(x[:, -1])
        self.pos[idx] = n_prefix
        self.seen[idx] = False

    # ── one frame for every row: what the graph runs ─────────────────────────

    def _local_step(self, x: torch.Tensor, depth: int) -> torch.Tensor:
        w, B, d = self.e.w, self.batch, self.d
        x = x + w.depth_embed[depth]
        for (norm1, qkv, out, norm2, ff1, ff2), cache in zip(w.local, self.local_cache):
            q, k, v = F.linear(norm1(x), qkv).view(B, 3, LOCAL_N_HEADS, 1, -1).unbind(1)
            cache[0, :, :, depth:depth + 1] = k
            cache[1, :, :, depth:depth + 1] = v
            attn = F.scaled_dot_product_attention(
                q, cache[0, :, :, :depth + 1], cache[1, :, :, :depth + 1])
            x = x + F.linear(attn.reshape(B, d), out)
            x = x + ff2(F.silu(ff1(norm2(x))))
        return w.local_ln_f(x)

    def _frame(self, text_topk: int, audio_topk: int) -> None:
        e, w, B, p = self.e, self.e.w, self.batch, self.params
        u, codes, seen = self.u, self.codes, self.seen

        # ── decode: control, then K codebooks ──
        h = self._local_step(self.hidden, 0)
        codes[:, 0] = _sample_rows(h @ w.control.T, u[:, 0], p[0], text_topk)
        x = w.slot_embed.expand(B, -1)  # audio follows "continue", whatever was decided
        penalty = p[3]
        for c in range(self.K):
            logits = self._local_step(x, c + 1) @ w.audio_heads[c]
            penalized = torch.where(logits < 0, logits * penalty, logits / penalty)
            logits = torch.where(seen[:, c], penalized, logits)
            code = _sample_rows(logits, u[:, c + 1], p[1], audio_topk, p[2])
            seen[:, c].scatter_(1, code[:, None], True)
            codes[:, c + 1] = code
            x = w.audio_embed[c].index_select(0, code)

        # ── advance the global transformer by that frame ──
        x = w.slot_embed + w.audio_embed_flat.index_select(
            0, (codes[:, 1:] + e._codebook_offsets).flatten()).view(B, self.K, -1).sum(1)
        x = x[:, None]                                   # (B, 1, d)
        pos = self.pos
        rope = _rope_rows(pos, e._freqs)
        self_mask = (self.positions[None] <= pos[:, None])[:, None, None]  # (B,1,1,S)
        H = e.n_heads
        for (norm_self, qkv, out, norm_cross, cross_q, cross_out, norm_ffn, ff1, ff2), \
                cache, (text_k, text_v) in zip(w.blocks, self.cache, self.text_kv):
            q, k, v = F.linear(norm_self(x), qkv).view(B, 1, 3, H, -1).unbind(2)
            q, k = _rotate(q.transpose(1, 2), rope), _rotate(k.transpose(1, 2), rope)
            v = v.transpose(1, 2)
            cache[0, self.arange_b, :, pos] = k[:, :, 0]
            cache[1, self.arange_b, :, pos] = v[:, :, 0]
            attn = F.scaled_dot_product_attention(q, cache[0], cache[1], self_mask)
            x = x + F.linear(attn.transpose(1, 2).flatten(2), out)
            q = F.linear(norm_cross(x), cross_q).view(B, 1, H, -1).transpose(1, 2)
            q = _rotate(_rms_norm(q), rope)
            attn = F.scaled_dot_product_attention(q, text_k, text_v, self.text_valid)
            x = x + F.linear(attn.transpose(1, 2).flatten(2), cross_out)
            x = x + ff2(F.silu(ff1(norm_ffn(x))))
        self.hidden.copy_(w.ln_f(x[:, 0]))
        # Idle rows stay put, so they never run past the cache.
        pos.add_(self.active.to(torch.long))

    # ── the same frame on the Triton kernels ─────────────────────────────────

    @staticmethod
    def _ln(x, norm):
        return F.layer_norm(x, norm.normalized_shape, norm.weight, norm.bias, norm.eps)

    def _ffn(self, x, norm, ff1, ff2) -> None:
        """x += W2 silu(W1 LN(x) + b1) + b2, in place."""
        f = self.ffn[:, :ff1.weight.shape[0]]
        torch.addmm(ff1.bias, self._ln(x, norm), ff1.weight.T, out=f)
        F.silu(f, inplace=True)
        x.addmm_(f, ff2.weight.T)
        x.add_(ff2.bias)

    def _local_layers_kernels(self, depth: int) -> None:
        x = self.x
        for (norm1, qkv, out, norm2, ff1, ff2), cache in zip(self.e.w.local, self.local_cache):
            torch.mm(self._ln(x, norm1), qkv.T, out=self.qkv)
            self.e.kernels.local_attention(self.qkv, cache, depth, self.attn, LOCAL_N_HEADS)
            x.addmm_(self.attn, out.T)
            self._ffn(x, norm2, ff1, ff2)

    def _frame_kernels(self, text_topk: int, audio_topk: int) -> None:
        k, e, w, x = self.kern, self.e, self.e.w, self.x
        u, codes, p = self.u, self.codes, self.params
        torch.add(self.hidden, w.depth_embed[0], out=x)
        self._local_layers_kernels(0)
        torch.mm(self._ln(x, w.local_ln_f), w.control.T, out=self.control_logits)
        k.sample(self.control_logits, u, p, codes, 0, text_topk)
        x.copy_(w.after_control.expand_as(x))
        for c in range(self.K):
            self._local_layers_kernels(c + 1)
            torch.mm(self._ln(x, w.local_ln_f), w.audio_heads[c], out=self.logits)
            last = c == self.K - 1
            k.sample(self.logits, u, p, codes, c + 1, audio_topk, seen=self.seen[:, c],
                     embed=None if last else w.audio_embed[c],
                     add=None if last else w.depth_embed[c + 2], x=x)

        k.embed_frame(codes[:, 1:], w.audio_embed, w.slot_embed, x)
        for (norm_self, qkv, out, norm_cross, cross_q, cross_out, norm_ffn, ff1, ff2), \
                cache, text_kv in zip(w.blocks, self.cache, self.text_kv):
            torch.mm(self._ln(x, norm_self), qkv.T, out=self.qkv)
            k.self_attention(self.qkv, cache, self.pos, e._freqs, self.attn, self.scratch)
            x.addmm_(self.attn, out.T)
            torch.mm(self._ln(x, norm_cross), cross_q.T, out=self.q)
            k.cross_attention(self.q, text_kv, self.text_len, self.pos, e._freqs, self.attn)
            x.addmm_(self.attn, cross_out.T)
            self._ffn(x, norm_ffn, ff1, ff2)
        self.hidden.copy_(self._ln(x, w.ln_f))
        self.pos.add_(self.active.to(torch.long))

    def _step(self, text_topk: int, audio_topk: int) -> None:
        key = (text_topk, audio_topk, self.cache.shape[4], self.text_kv.shape[4])
        graph = self.graphs.get(key)
        if graph is not None:
            graph.replay()
            return
        # The eager run is this frame's real work and the warm-up a capture
        # needs; capturing records the kernels without running them.
        frame = self._frame_kernels if self.kern is not None else self._frame
        frame(text_topk, audio_topk)
        if self.device.type == "cuda":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                frame(text_topk, audio_topk)
            self.graphs[key] = graph

    # ── the public call ──────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(self, requests: list, min_frames: int, max_frames: int, eoa_extra_frames: int,
                 text_temperature: float, text_topk: int, audio_temperature: float,
                 audio_topk: int, audio_topp: float, audio_repetition_penalty: float,
                 generator: torch.Generator | None = None) -> list:
        """Generate every request's frames; returns a list of (T_i, K) int64 arrays."""
        with self.e._lock, self.e._on_device():
            return self._generate(requests, min_frames, max_frames, eoa_extra_frames,
                                  text_temperature, text_topk, audio_temperature, audio_topk,
                                  audio_topp, audio_repetition_penalty, generator)

    def _generate(self, requests, min_frames, max_frames, eoa_extra_frames, text_temperature,
                  text_topk, audio_temperature, audio_topk, audio_topp, audio_repetition_penalty,
                  generator) -> list:
        B, cuda = self.batch, self.device.type == "cuda"
        hp = self.host_params.numpy()
        hp[:] = (text_temperature, audio_temperature, audio_topp, audio_repetition_penalty)
        self.params.copy_(self.host_params)
        text_topk, audio_topk = int(text_topk), int(audio_topk)
        extra = max(0, int(eoa_extra_frames))

        queue = list(requests)[::-1]           # pop() takes them in order
        slots: list = [None] * B               # request held by each row
        host_active = self.host_active.numpy()
        host_active[:] = False
        self.active.zero_()
        self.pos.zero_()

        def fill(rows: list) -> None:
            take = [(r, queue.pop()) for r in rows if queue]
            if not take:
                return
            self._prefill([r for r, _ in take], [q for _, q in take])
            for r, q in take:
                slots[r] = q
                host_active[r] = True

        fill(list(range(B)))
        while any(s is not None for s in slots):
            self.active.copy_(self.host_active, non_blocking=cuda)
            needed = int(self.n_prefix + max(len(s.frames) for s in slots if s is not None) + 2)
            if needed > self.cache.shape[4]:
                self._ensure(needed, 0)
            torch.rand(self.u.shape, device=self.device, generator=generator, out=self.u)
            self._step(text_topk, audio_topk)
            self.host_codes.copy_(self.codes, non_blocking=cuda)
            if cuda:
                torch.cuda.current_stream(self.device).synchronize()
            out = self.host_codes.numpy()

            done = []
            for r, req in enumerate(slots):
                if req is None:
                    continue
                t = len(req.frames)
                is_eoa = out[r, 0] == 1 and t >= min_frames and req.tail_left is None
                if is_eoa:
                    req.tail_left = extra
                if (req.tail_left is not None and req.tail_left <= 0) or t >= max_frames:
                    done.append(r)
                    continue
                req.frames.append(out[r, 1:].copy())
                if req.tail_left is not None:
                    req.tail_left -= 1
                    if req.tail_left <= 0:
                        done.append(r)
            for r in done:
                slots[r] = None
                host_active[r] = False
            if done and queue:
                fill(done)

        return [np.stack(r.frames) if r.frames else np.zeros((0, self.K), dtype=np.int64)
                for r in requests]


def _rope_full(n: int, d_head: int, device) -> tuple:
    half = torch.arange(d_head // 2, device=device, dtype=torch.float32)
    freqs = torch.exp(-np.log(10_000.0) * half * 2.0 / d_head)
    angles = torch.arange(n, device=device, dtype=torch.float32)[:, None] * freqs
    return angles.cos(), angles.sin()
