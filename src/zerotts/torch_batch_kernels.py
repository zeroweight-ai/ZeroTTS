"""Triton kernels for batched synthesis (zerotts.torch_batch).

The per-frame work of B independent utterances. The matrix products are
cuBLAS GEMMs at these batch sizes; what is left over — attention, sampling,
embedding lookups — would otherwise be a long tail of tiny PyTorch kernels per
step (topk, softmax, cumsum, compares, gathers, masked writes...), and with
the step captured as one CUDA graph that tail, not the arithmetic, is what a
frame costs. Here each is one launch for all rows.

They are zerotts.torch_kernels' attention and sampling kernels with every
per-utterance value read per row: position, text length, draws, codes,
repetition history. Rows never interact (there is no guidance row).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .torch_kernels import _rotate_pair, _scores

_SPLITS = 8


# ── global transformer: self-attention, one position per row ─────────────────

@triton.jit(do_not_specialize=['n_rows', 'S'])
def _self_partial(qkv_ptr, cache_ptr, part_ptr, pos_ptr, freqs_ptr, n_rows, stride_qkv, scale, S,
                  H: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    row = pid // H
    h = pid % H
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    pos = tl.load(pos_ptr + row)
    base = qkv_ptr + row * stride_qkv + h * D
    qe, qo = _rotate_pair(tl.load(base + 2 * ri), tl.load(base + 2 * ri + 1),
                          pos.to(tl.float32), tl.load(freqs_ptr + ri))
    chunk = tl.cdiv(tl.cdiv(pos, SPLITS), BLOCK_S) * BLOCK_S
    lo = split * chunk
    hi = tl.minimum(pos, lo + chunk)
    k_cache = cache_ptr + (row * H + h) * S * D
    v_cache = cache_ptr + ((n_rows + row) * H + h) * S * D
    m = float("-inf")
    total = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)
    for s0 in range(lo, hi, BLOCK_S):
        rs = s0 + tl.arange(0, BLOCK_S)
        smask = rs < hi
        scores = _scores(k_cache + rs[:, None] * D, ri, qe, qo, smask, scale)
        m_new = tl.maximum(m, tl.max(scores, axis=0))
        correction = tl.exp(m - m_new)
        p = tl.exp(scores - m_new)
        values = tl.load(v_cache + rs[:, None] * D + rd[None, :], mask=smask[:, None], other=0.0)
        acc = acc * correction + tl.sum(p[:, None] * values, axis=0)
        total = total * correction + tl.sum(p, axis=0)
        m = m_new
    out = part_ptr + (pid * SPLITS + split) * (D + 2)
    tl.store(out + rd, acc)
    tl.store(out + D, m)
    tl.store(out + D + 1, total)


@triton.jit(do_not_specialize=['n_rows', 'S'])
def _self_merge(qkv_ptr, cache_ptr, part_ptr, out_ptr, pos_ptr, freqs_ptr, n_rows, stride_qkv,
                stride_out, scale, S, H: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    h = pid % H
    d_model = H * D
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    pos = tl.load(pos_ptr + row)
    pos_f = pos.to(tl.float32)
    freqs = tl.load(freqs_ptr + ri)
    base = qkv_ptr + row * stride_qkv + h * D
    qe, qo = _rotate_pair(tl.load(base + 2 * ri), tl.load(base + 2 * ri + 1), pos_f, freqs)
    ke, ko = _rotate_pair(tl.load(base + d_model + 2 * ri), tl.load(base + d_model + 2 * ri + 1),
                          pos_f, freqs)
    v = tl.load(base + 2 * d_model + rd)
    k_cache = cache_ptr + (row * H + h) * S * D
    v_cache = cache_ptr + ((n_rows + row) * H + h) * S * D
    tl.store(k_cache + pos * D + 2 * ri, ke)
    tl.store(k_cache + pos * D + 2 * ri + 1, ko)
    tl.store(v_cache + pos * D + rd, v)
    s_new = (tl.sum(qe * ke, axis=0) + tl.sum(qo * ko, axis=0)) * scale
    rp = tl.arange(0, SPLITS)
    parts = part_ptr + (pid * SPLITS + rp) * (D + 2)
    m_parts = tl.load(parts + D)
    t_parts = tl.load(parts + D + 1)
    m = tl.maximum(s_new, tl.max(m_parts, axis=0))
    w_new = tl.exp(s_new - m)
    w_parts = tl.where(t_parts > 0, tl.exp(m_parts - m), 0.0)
    acc_parts = tl.load(parts[:, None] + rd[None, :])
    acc = v * w_new + tl.sum(acc_parts * w_parts[:, None], axis=0)
    total = w_new + tl.sum(t_parts * w_parts, axis=0)
    tl.store(out_ptr + row * stride_out + h * D + rd, acc / total)


def self_attention_scratch(rows: int, n_heads: int, d_head: int, device) -> torch.Tensor:
    return torch.zeros(rows * n_heads * _SPLITS * (d_head + 2), device=device)


def self_attention(qkv, cache, pos, freqs, out, scratch) -> None:
    """qkv (B, 3d), each row at its own position ``pos[b]``; cache (2, B, H, S, D)
    of one layer. Writes the new K/V into the cache and the attention to ``out``."""
    rows = qkv.shape[0]
    _, _, H, S, D = cache.shape
    scale = D ** -0.5
    _self_partial[(rows * H, _SPLITS)](
        qkv, cache, scratch, pos, freqs, rows, qkv.stride(0), scale, S,
        H=H, D=D, SPLITS=_SPLITS, BLOCK_S=32, num_warps=2)
    _self_merge[(rows * H,)](
        qkv, cache, scratch, out, pos, freqs, rows, qkv.stride(0), out.stride(0), scale, S,
        H=H, D=D, SPLITS=_SPLITS, num_warps=2)


# ── global transformer: cross-attention to each row's own text ───────────────

@triton.jit(do_not_specialize=['n_rows', 'L'])
def _cross(q_ptr, kv_ptr, out_ptr, pos_ptr, len_ptr, freqs_ptr, n_rows, stride_q, stride_out,
           scale, eps, L, H: tl.constexpr, D: tl.constexpr, BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    h = pid % H
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    n_text = tl.load(len_ptr + row)
    pos_f = tl.load(pos_ptr + row).to(tl.float32)
    base = q_ptr + row * stride_q + h * D
    qe = tl.load(base + 2 * ri)
    qo = tl.load(base + 2 * ri + 1)
    rstd = 1.0 / tl.sqrt((tl.sum(qe * qe, axis=0) + tl.sum(qo * qo, axis=0)) / D + eps)
    qe, qo = _rotate_pair(qe * rstd, qo * rstd, pos_f, tl.load(freqs_ptr + ri))
    k_text = kv_ptr + (row * H + h) * L * D
    v_text = kv_ptr + ((n_rows + row) * H + h) * L * D
    m = float("-inf")
    total = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)
    for s0 in range(0, n_text, BLOCK_L):
        rs = s0 + tl.arange(0, BLOCK_L)
        smask = rs < n_text
        scores = _scores(k_text + rs[:, None] * D, ri, qe, qo, smask, scale)
        m_new = tl.maximum(m, tl.max(scores, axis=0))
        correction = tl.exp(m - m_new)
        p = tl.exp(scores - m_new)
        values = tl.load(v_text + rs[:, None] * D + rd[None, :], mask=smask[:, None], other=0.0)
        acc = acc * correction + tl.sum(p[:, None] * values, axis=0)
        total = total * correction + tl.sum(p, axis=0)
        m = m_new
    tl.store(out_ptr + row * stride_out + h * D + rd, acc / tl.maximum(total, 1e-30))


def cross_attention(q, text_kv, text_len, pos, freqs, out) -> None:
    """q (B, d) before its RMS norm and RoPE; text_kv (2, B, H, L, D) of one
    layer; row b reads its first ``text_len[b]`` tokens."""
    rows = q.shape[0]
    _, _, H, L, D = text_kv.shape
    _cross[(rows * H,)](
        q, text_kv, out, pos, text_len, freqs, rows, q.stride(0), out.stride(0), D ** -0.5, 1e-6,
        L, H=H, D=D, BLOCK_L=64, num_warps=4)


# ── sampling: one program per row ────────────────────────────────────────────

@triton.jit(do_not_specialize=['V', 'slot', 'topk', 'd_model'])
def _sample_rows(logits_ptr, stride_logits, V, seen_ptr, stride_seen, draws_ptr, stride_draws,
                 params_ptr, codes_ptr, stride_codes, slot, topk, embed_ptr, add_ptr, x_ptr,
                 stride_x, d_model, V_BLOCK: tl.constexpr, AUDIO: tl.constexpr,
                 NEXT: tl.constexpr, D_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    rv = tl.arange(0, V_BLOCK)
    vmask = rv < V
    logits = tl.load(logits_ptr + row * stride_logits + rv, mask=vmask, other=0.0)
    if AUDIO:
        temperature = tl.load(params_ptr + 1)
        topp = tl.minimum(tl.maximum(tl.load(params_ptr + 2), 1e-6), 1.0)
        penalty = tl.load(params_ptr + 3)
        seen = tl.load(seen_ptr + row * stride_seen + rv, mask=vmask, other=0) != 0
        penalized = tl.where(logits < 0, logits * penalty, logits / penalty)
        logits = tl.where(seen, penalized, logits)
    else:
        temperature = tl.load(params_ptr + 0)
        topp = 1.0
    scaled = tl.where(vmask, logits / tl.maximum(temperature, 1e-4), float("-inf"))

    # Top-k by sorting (value, index) pairs packed into one int64 (as in
    # zerotts.torch_kernels: equal values keep their index order).
    bits = scaled.to(tl.int32, bitcast=True)
    ordered = (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32, bitcast=True).to(tl.int64)
    keys = tl.sort((ordered << 16) | (65535 - rv).to(tl.int64), descending=True)
    index = 65535 - (keys & 65535).to(tl.int32)
    ordered = (keys >> 16).to(tl.uint32).to(tl.int32, bitcast=True)
    bits = tl.where(ordered < 0, ordered ^ -2147483648, ~ordered)
    values = bits.to(tl.float32, bitcast=True)

    rank = tl.arange(0, V_BLOCK)
    values = tl.where(rank < tl.minimum(tl.maximum(topk, 1), V), values, float("-inf"))
    e = tl.exp(values - tl.max(values, axis=0))
    probs = e / tl.sum(e, axis=0)
    drop = (tl.cumsum(probs, axis=0) - probs) > topp
    values = tl.where(drop, float("-inf"), values)
    e = tl.exp(values - tl.max(values, axis=0))
    cdf = tl.cumsum(e / tl.sum(e, axis=0), axis=0)
    u = tl.minimum(tl.maximum(tl.load(draws_ptr + row * stride_draws + slot), 0.0), 0.999999)
    first = tl.min(tl.where(cdf > u, rank, V_BLOCK), axis=0)
    first = tl.where(first == V_BLOCK, 0, first)
    code = tl.sum(tl.where(rank == first, index, 0), axis=0)
    tl.store(codes_ptr + row * stride_codes + slot, code.to(tl.int64))
    if AUDIO:
        tl.store(seen_ptr + row * stride_seen + code, 1)
    if NEXT:
        rd = tl.arange(0, D_BLOCK)
        dmask = rd < d_model
        x = tl.load(embed_ptr + code * d_model + rd, mask=dmask) + tl.load(add_ptr + rd, mask=dmask)
        tl.store(x_ptr + row * stride_x + rd, x, mask=dmask)


def sample(logits, draws, params, codes, slot: int, topk: int, seen=None, embed=None, add=None,
           x=None) -> None:
    """Row b draws from logits[b] with draws[b, slot] into codes[b, slot].

    With ``seen`` (B, V) — a channel's slice of the repetition history — this is
    an audio channel: repetition penalty and top-p apply and the code is marked
    seen. With ``embed`` the next channel's input embed[code] + add goes to x[b].
    """
    rows, V = logits.shape
    audio, nxt = seen is not None, embed is not None
    d_model = embed.shape[1] if nxt else 1
    seen_u8 = seen.view(torch.uint8) if audio else codes
    _sample_rows[(rows,)](
        logits, logits.stride(0), V, seen_u8, seen_u8.stride(0) if audio else 0,
        draws, draws.stride(0), params, codes, codes.stride(0), slot, int(topk),
        embed if nxt else logits, add if nxt else logits, x if nxt else logits,
        x.stride(0) if nxt else 0, d_model,
        V_BLOCK=max(16, triton.next_power_of_2(V)), AUDIO=audio, NEXT=nxt,
        D_BLOCK=triton.next_power_of_2(d_model), num_warps=4)


# ── a frame's input embedding, per row ───────────────────────────────────────

@triton.jit(do_not_specialize=['K', 'rows_per_book', 'd_model'])
def _embed_rows(codes_ptr, stride_codes, table_ptr, base_ptr, x_ptr, stride_x, K, rows_per_book,
                d_model, D_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    rd = tl.arange(0, D_BLOCK)
    dmask = rd < d_model
    acc = tl.zeros((D_BLOCK,), dtype=tl.float32)
    for c in range(K):
        code = tl.load(codes_ptr + row * stride_codes + c)
        acc += tl.load(table_ptr + (c * rows_per_book + code) * d_model + rd, mask=dmask, other=0.0)
    x = tl.load(base_ptr + rd, mask=dmask, other=0.0) + acc
    tl.store(x_ptr + row * stride_x + rd, x, mask=dmask)


def embed_frame(codes, table, base, x) -> None:
    """x[b] = base + sum_c table[c, codes[b, c]]; codes (B, K), table (K, V+1, d)."""
    K, rows_per_book, d_model = table.shape
    _embed_rows[(x.shape[0],)](
        codes, codes.stride(0), table, base, x, x.stride(0), K, rows_per_book, d_model,
        D_BLOCK=triton.next_power_of_2(d_model), num_warps=4)
