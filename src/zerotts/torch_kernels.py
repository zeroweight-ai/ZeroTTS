"""Triton kernels for the per-frame path of zerotts.torch_backend on a CUDA GPU.

At batch 1 a frame is ~1 300 tiny PyTorch kernels: matrix-vector products
that cuBLAS runs at a fraction of the memory bandwidth, and between them
layer norms, adds, an attention over at most 17 keys and a dozen ops per
sampled code. These kernels fold each run of them into one launch:

  * ``gemv``: y = act(LN(x) @ W.T + b) + residual, for one or two rows (two
    with CFG), reading W once for both;
  * ``local_attention``: one step of the local transformer's attention,
    writing the new key and value into its cache;
  * ``self_attention``: one step of the global transformer's, with RoPE, over
    the positions actually filled (read from the device, so a captured graph
    serves every step);
  * ``cross_attention``: the per-head RMS norm, RoPE and attention to the text;
  * ``sample``: guidance, the repetition penalty, temperature, top-k, top-p
    and the draw, then the next channel's input embedding;
  * ``embed_frame``: a frame's 16 code embeddings summed.

The arithmetic is the PyTorch path's; only the order of the float additions
differs, so the output matches it (and the CPU's) up to rounding. Triton
comes with PyTorch's CUDA wheels on Linux; where it is missing the engine
runs the PyTorch path instead (zerotts.torch_backend.kernels_available).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Every kernel names the integer arguments that vary between its call sites
# (sizes, the channel index, the row count) in do_not_specialize: Triton would
# otherwise compile a variant for each value that is 1 or a multiple of 16, and
# a first run would spend half a minute compiling instead of a few seconds.

# ── matrix-vector product ────────────────────────────────────────────────────


@triton.jit(do_not_specialize=['N', 'K', 'rows'])
def _gemv_kernel(x_ptr, w_ptr, bias_ptr, res_ptr, y_ptr, lnw_ptr, lnb_ptr,
                 N, K, stride_x, stride_res, stride_y, eps, rows,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 LN_BLOCK: tl.constexpr, HAS_LN: tl.constexpr, HAS_BIAS: tl.constexpr,
                 SILU: tl.constexpr, HAS_RES: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = rn < N
    mean0 = 0.0
    rstd0 = 1.0
    mean1 = 0.0
    rstd1 = 1.0
    if HAS_LN:
        # Every program normalizes the whole row itself: it is a few KB that
        # stay in cache, and it saves a launch and a round trip to memory.
        rl = tl.arange(0, LN_BLOCK)
        lmask = rl < K
        xa = tl.load(x_ptr + rl, mask=lmask, other=0.0)
        mean0 = tl.sum(xa, axis=0) / K
        da = tl.where(lmask, xa - mean0, 0.0)
        rstd0 = 1.0 / tl.sqrt(tl.sum(da * da, axis=0) / K + eps)
        if rows == 2:
            xb = tl.load(x_ptr + stride_x + rl, mask=lmask, other=0.0)
            mean1 = tl.sum(xb, axis=0) / K
            db = tl.where(lmask, xb - mean1, 0.0)
            rstd1 = 1.0 / tl.sqrt(tl.sum(db * db, axis=0) / K + eps)
    acc0 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        kmask = rk < K
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :],
                    mask=nmask[:, None] & kmask[None, :], other=0.0)
        if HAS_LN:
            g = tl.load(lnw_ptr + rk, mask=kmask, other=0.0)
            b = tl.load(lnb_ptr + rk, mask=kmask, other=0.0)
        x0 = tl.load(x_ptr + rk, mask=kmask, other=0.0)
        if HAS_LN:
            x0 = tl.where(kmask, (x0 - mean0) * rstd0 * g + b, 0.0)
        acc0 += w * x0[None, :]
        if rows == 2:
            x1 = tl.load(x_ptr + stride_x + rk, mask=kmask, other=0.0)
            if HAS_LN:
                x1 = tl.where(kmask, (x1 - mean1) * rstd1 * g + b, 0.0)
            acc1 += w * x1[None, :]
    if HAS_BIAS:
        bias = tl.load(bias_ptr + rn, mask=nmask, other=0.0)
    y0 = tl.sum(acc0, axis=1)
    if HAS_BIAS:
        y0 += bias
    if SILU:
        y0 = y0 * tl.sigmoid(y0)
    if HAS_RES:
        y0 += tl.load(res_ptr + rn, mask=nmask, other=0.0)
    tl.store(y_ptr + rn, y0, mask=nmask)
    if rows == 2:
        y1 = tl.sum(acc1, axis=1)
        if HAS_BIAS:
            y1 += bias
        if SILU:
            y1 = y1 * tl.sigmoid(y1)
        if HAS_RES:
            y1 += tl.load(res_ptr + stride_res + rn, mask=nmask, other=0.0)
        tl.store(y_ptr + stride_y + rn, y1, mask=nmask)


def gemv(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, bias=None, ln=None,
         silu: bool = False, residual: torch.Tensor | None = None) -> torch.Tensor:
    """out = act(LN(x) @ w.T + bias) + residual, for x (B, K) with B <= 2.

    ``w`` is (N, K) contiguous; ``ln`` a LayerNorm module or None. ``residual``
    may be ``out`` itself: each output element reads only its own residual.
    """
    rows, K = x.shape
    N = w.shape[0]
    if K >= 1536:
        block_n, block_k, warps = 2, 512, 4
    elif N <= 1024:
        block_n, block_k, warps = 2, 256, 4
    else:
        block_n, block_k, warps = 4, 256, 4
    _gemv_kernel[(triton.cdiv(N, block_n),)](
        x, w, bias if bias is not None else w, residual if residual is not None else out, out,
        ln.weight if ln is not None else w, ln.bias if ln is not None else w,
        N, K, x.stride(0), residual.stride(0) if residual is not None else 0, out.stride(0),
        ln.eps if ln is not None else 0.0, rows,
        BLOCK_N=block_n, BLOCK_K=block_k,
        LN_BLOCK=triton.next_power_of_2(K) if ln is not None else 1,
        HAS_LN=ln is not None, HAS_BIAS=bias is not None, SILU=silu,
        HAS_RES=residual is not None, num_warps=warps)
    return out


# ── attention ────────────────────────────────────────────────────────────────


@triton.jit(do_not_specialize=['depth', 'n_rows'])
def _local_attention_kernel(qkv_ptr, cache_ptr, out_ptr, depth, n_rows, stride_qkv, stride_out,
                            scale, H: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                            D_BLOCK: tl.constexpr, S_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    h = pid % H
    d_model = H * D
    rd = tl.arange(0, D_BLOCK)
    dmask = rd < D
    base = qkv_ptr + row * stride_qkv + h * D
    q = tl.load(base + rd, mask=dmask, other=0.0)
    k = tl.load(base + d_model + rd, mask=dmask, other=0.0)
    v = tl.load(base + 2 * d_model + rd, mask=dmask, other=0.0)
    # Cache (2, rows, H, S, D) for this layer.
    k_cache = cache_ptr + (row * H + h) * S * D
    v_cache = cache_ptr + ((n_rows + row) * H + h) * S * D
    tl.store(k_cache + depth * D + rd, k, mask=dmask)
    tl.store(v_cache + depth * D + rd, v, mask=dmask)
    # The earlier channels from the cache, this one from registers: a load
    # right after another thread's store of the same address is not ordered.
    rs = tl.arange(0, S_BLOCK)
    smask = rs < depth
    m2 = smask[:, None] & dmask[None, :]
    keys = tl.load(k_cache + rs[:, None] * D + rd[None, :], mask=m2, other=0.0)
    scores = tl.where(smask, tl.sum(keys * q[None, :], axis=1) * scale, float("-inf"))
    s_new = tl.sum(k * q, axis=0) * scale
    m = tl.maximum(tl.max(scores, axis=0), s_new)
    p = tl.exp(scores - m)
    p_new = tl.exp(s_new - m)
    values = tl.load(v_cache + rs[:, None] * D + rd[None, :], mask=m2, other=0.0)
    out = (tl.sum(p[:, None] * values, axis=0) + p_new * v) / (tl.sum(p, axis=0) + p_new)
    tl.store(out_ptr + row * stride_out + h * D + rd, out, mask=dmask)


def local_attention(qkv: torch.Tensor, cache: torch.Tensor, depth: int, out: torch.Tensor,
                    n_heads: int) -> torch.Tensor:
    """qkv (B, 3d) for channel ``depth``; cache (2, B, H, S, D) of one layer."""
    rows = qkv.shape[0]
    _, _, H, S, D = cache.shape
    _local_attention_kernel[(rows * H,)](
        qkv, cache, out, depth, rows, qkv.stride(0), out.stride(0), D ** -0.5,
        H=H, D=D, S=S, D_BLOCK=triton.next_power_of_2(D),
        S_BLOCK=max(16, triton.next_power_of_2(S)), num_warps=4)
    return out


@triton.jit
def _scores(rows_ptr, ri, qe, qo, smask, scale):
    """Scaled dot products of q (as its even and odd halves) with the keys at
    ``rows_ptr`` (one row per position, channels interleaved); -inf where
    ``smask`` is false."""
    keys_e = tl.load(rows_ptr + 2 * ri[None, :], mask=smask[:, None], other=0.0)
    keys_o = tl.load(rows_ptr + 2 * ri[None, :] + 1, mask=smask[:, None], other=0.0)
    dots = tl.sum(keys_e * qe[None, :], axis=1) + tl.sum(keys_o * qo[None, :], axis=1)
    return tl.where(smask, dots * scale, float("-inf"))


@triton.jit
def _rotate_pair(even, odd, pos_f, freqs):
    angles = pos_f * freqs
    c = tl.cos(angles)
    s = tl.sin(angles)
    return even * c - odd * s, even * s + odd * c


# The global transformer's self-attention reads up to every position of the
# utterance so far, a few hundred to a few thousand keys per head. One program
# per head would leave most of the GPU idle, so the keys are split across
# _SPLITS programs per head (flash decoding), and a second kernel merges their
# partial softmaxes with the new position's own score.
_SPLITS = 16


@triton.jit(do_not_specialize=['n_rows', 'S'])
def _self_attention_partial_kernel(qkv_ptr, cache_ptr, part_ptr, pos_ptr, freqs_ptr, n_rows,
                                   stride_qkv, scale, S, H: tl.constexpr, D: tl.constexpr,
                                   SPLITS: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    row = pid // H
    h = pid % H
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    pos = tl.load(pos_ptr)
    base = qkv_ptr + row * stride_qkv + h * D
    qe, qo = _rotate_pair(tl.load(base + 2 * ri), tl.load(base + 2 * ri + 1),
                          pos.to(tl.float32), tl.load(freqs_ptr + ri))
    # This program's share of positions 0 .. pos-1, in whole blocks.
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
def _self_attention_merge_kernel(qkv_ptr, cache_ptr, part_ptr, out_ptr, pos_ptr, freqs_ptr, n_rows,
                                 stride_qkv, stride_out, scale, S, H: tl.constexpr,
                                 D: tl.constexpr, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    h = pid % H
    d_model = H * D
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    pos = tl.load(pos_ptr)
    pos_f = pos.to(tl.float32)
    freqs = tl.load(freqs_ptr + ri)
    base = qkv_ptr + row * stride_qkv + h * D
    # RoPE rotates ADJACENT channels, so q and k are kept as their even and
    # odd halves; a dot product is the same sum either way.
    qe, qo = _rotate_pair(tl.load(base + 2 * ri), tl.load(base + 2 * ri + 1), pos_f, freqs)
    ke, ko = _rotate_pair(tl.load(base + d_model + 2 * ri), tl.load(base + d_model + 2 * ri + 1),
                          pos_f, freqs)
    v = tl.load(base + 2 * d_model + rd)
    # The new position goes into the cache here, after the partial kernel,
    # which reads only the positions before it.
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


def self_attention(qkv: torch.Tensor, cache: torch.Tensor, pos: torch.Tensor, freqs: torch.Tensor,
                   out: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    """qkv (B, 3d) at position ``pos`` (a 1-element device tensor); cache
    (2, B, H, S, D) of one layer, filled below ``pos``. ``scratch`` holds
    B * H * _SPLITS * (D + 2) floats."""
    rows = qkv.shape[0]
    _, _, H, S, D = cache.shape
    scale = D ** -0.5
    _self_attention_partial_kernel[(rows * H, _SPLITS)](
        qkv, cache, scratch, pos, freqs, rows, qkv.stride(0), scale, S,
        H=H, D=D, SPLITS=_SPLITS, BLOCK_S=32, num_warps=2)
    _self_attention_merge_kernel[(rows * H,)](
        qkv, cache, scratch, out, pos, freqs, rows, qkv.stride(0), out.stride(0), scale, S,
        H=H, D=D, SPLITS=_SPLITS, num_warps=2)
    return out


def self_attention_scratch(rows: int, n_heads: int, d_head: int, device) -> torch.Tensor:
    return torch.zeros(rows * n_heads * _SPLITS * (d_head + 2), device=device)


@triton.jit(do_not_specialize=['n_rows', 'L'])
def _cross_attention_kernel(q_ptr, kv_ptr, out_ptr, pos_ptr, len_ptr, freqs_ptr, n_rows, stride_q,
                            stride_out, scale, eps, L, H: tl.constexpr, D: tl.constexpr,
                            BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    h = pid % H
    HALF: tl.constexpr = D // 2
    ri = tl.arange(0, HALF)
    rd = tl.arange(0, D)
    n_text = tl.load(len_ptr)
    pos_f = tl.load(pos_ptr).to(tl.float32)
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
    tl.store(out_ptr + row * stride_out + h * D + rd, acc / total)


def cross_attention(q: torch.Tensor, text_kv: torch.Tensor, text_len: torch.Tensor,
                    pos: torch.Tensor, freqs: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """q (B, d) before its RMS norm and RoPE; text_kv (2, B, H, L, D) of one
    layer, valid below ``text_len`` (a 1-element device tensor)."""
    rows = q.shape[0]
    _, _, H, L, D = text_kv.shape
    _cross_attention_kernel[(rows * H,)](
        q, text_kv, out, pos, text_len, freqs, rows, q.stride(0), out.stride(0), D ** -0.5, 1e-6, L,
        H=H, D=D, BLOCK_L=64, num_warps=4)
    return out


# ── sampling ─────────────────────────────────────────────────────────────────


@triton.jit(do_not_specialize=['V', 'slot_index', 'topk', 'rows', 'd_model'])
def _sample_kernel(logits_ptr, stride_logits, V, seen_ptr, draws_ptr, params_ptr, codes_ptr,
                   slot_index, topk, embed_ptr, add_ptr, x_ptr, stride_x, d_model, rows,
                   V_BLOCK: tl.constexpr, AUDIO: tl.constexpr,
                   NEXT: tl.constexpr, D_BLOCK: tl.constexpr):
    rv = tl.arange(0, V_BLOCK)
    vmask = rv < V
    logits = tl.load(logits_ptr + rv, mask=vmask, other=0.0)
    if AUDIO:
        temperature = tl.load(params_ptr + 1)
        topp = tl.minimum(tl.maximum(tl.load(params_ptr + 2), 1e-6), 1.0)
        penalty = tl.load(params_ptr + 3)
        if rows == 2:
            # Guidance: the unconditional row's logits pushed away from.
            other = tl.load(logits_ptr + stride_logits + rv, mask=vmask, other=0.0)
            logits = logits + (tl.load(params_ptr + 4) - 1.0) * (logits - other)
        seen = tl.load(seen_ptr + rv, mask=vmask, other=0) != 0
        penalized = tl.where(logits < 0, logits * penalty, logits / penalty)
        logits = tl.where(seen, penalized, logits)
    else:
        temperature = tl.load(params_ptr + 0)
        topp = 1.0
    scaled = tl.where(vmask, logits / tl.maximum(temperature, 1e-4), float("-inf"))

    # Top-k by sorting (value, index) pairs packed into one int64: the value's
    # bits made order-preserving, then the index, so equal values keep their
    # index order.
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
    # Drop a rank once the mass before it already covers topp.
    drop = (tl.cumsum(probs, axis=0) - probs) > topp
    values = tl.where(drop, float("-inf"), values)
    e = tl.exp(values - tl.max(values, axis=0))
    cdf = tl.cumsum(e / tl.sum(e, axis=0), axis=0)
    u = tl.minimum(tl.maximum(tl.load(draws_ptr + slot_index), 0.0), 0.999999)
    first = tl.min(tl.where(cdf > u, rank, V_BLOCK), axis=0)
    first = tl.where(first == V_BLOCK, 0, first)
    code = tl.sum(tl.where(rank == first, index, 0), axis=0)
    tl.store(codes_ptr + slot_index, code.to(tl.int64))
    if AUDIO:
        tl.store(seen_ptr + code, 1)
    if NEXT:
        # The next channel's input: this code's embedding plus its depth's.
        rd = tl.arange(0, D_BLOCK)
        dmask = rd < d_model
        x = tl.load(embed_ptr + code * d_model + rd, mask=dmask) + tl.load(add_ptr + rd, mask=dmask)
        tl.store(x_ptr + rd, x, mask=dmask)
        if rows == 2:
            tl.store(x_ptr + stride_x + rd, x, mask=dmask)


def sample(logits: torch.Tensor, draws: torch.Tensor, params: torch.Tensor, codes: torch.Tensor,
           slot_index: int, topk: int, seen=None, embed=None, add=None, x=None) -> None:
    """Draw one code from logits (B, V) into ``codes[slot_index]``.

    With ``seen`` this is an audio channel: guidance, the repetition penalty and
    top-p apply, and the code is marked seen. With ``embed`` the next channel's
    input, embed[code] + add, is written to every row of ``x``.
    """
    rows, V = logits.shape
    audio, nxt = seen is not None, embed is not None
    d_model = embed.shape[1] if nxt else 1
    _sample_kernel[(1,)](
        logits, logits.stride(0), V, seen.view(torch.uint8) if audio else codes,
        draws, params, codes,
        slot_index, int(topk), embed if nxt else logits, add if nxt else logits,
        x if nxt else logits, x.stride(0) if nxt else 0, d_model, rows,
        V_BLOCK=max(16, triton.next_power_of_2(V)), AUDIO=audio, NEXT=nxt,
        D_BLOCK=triton.next_power_of_2(d_model), num_warps=4)


# ── a frame's input embedding ────────────────────────────────────────────────


@triton.jit(do_not_specialize=['K', 'rows_per_book', 'd_model', 'rows'])
def _embed_frame_kernel(codes_ptr, table_ptr, base_ptr, x_ptr, stride_x, K, rows_per_book,
                        d_model, rows, D_BLOCK: tl.constexpr):
    rd = tl.arange(0, D_BLOCK)
    dmask = rd < d_model
    acc = tl.zeros((D_BLOCK,), dtype=tl.float32)
    for c in range(K):
        code = tl.load(codes_ptr + c)
        acc += tl.load(table_ptr + (c * rows_per_book + code) * d_model + rd, mask=dmask, other=0.0)
    x = tl.load(base_ptr + rd, mask=dmask, other=0.0) + acc
    tl.store(x_ptr + rd, x, mask=dmask)
    if rows == 2:
        tl.store(x_ptr + stride_x + rd, x, mask=dmask)


def embed_frame(codes: torch.Tensor, table: torch.Tensor, base: torch.Tensor,
                x: torch.Tensor) -> None:
    """x[b] = base + sum_c table[c, codes[c]] for every row b; table (K, V+1, d)."""
    K, rows_per_book, d_model = table.shape
    _embed_frame_kernel[(1,)](
        codes, table, base, x, x.stride(0), K, rows_per_book, d_model, x.shape[0],
        D_BLOCK=triton.next_power_of_2(d_model), num_warps=4)
