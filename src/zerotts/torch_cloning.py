"""Voice cloning in PyTorch — what ``device="cuda"`` clones with.

Cloning is two networks: the MOSS codec ENCODER (reference waveform -> RVQ
codes) and ZeroTTS's own voice encoder (codes -> ``n_voice_queries`` latents).
On the CPU both run from ONNX graphs (zerotts.cloning). With a torch device
they run here, next to the TTS model, so a clone costs a few milliseconds of
GPU instead of a third of a second of CPU:

  * :class:`TorchMossEncoder` — upstream's PyTorch MOSS-Audio-Tokenizer-Nano
    (``OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano``, Apache-2.0), loaded with
    ``transformers`` from its own modeling code, at a pinned revision. Same
    interface as zerotts.codec.MossCodecEncoder.
  * :class:`TorchVoiceEncoder` — the voice encoder, with its weights read from
    ``model.safetensors`` (the ``voice_encoder.*`` tensors) and the backbone's
    audio embedding tables, which it shares.

Reference preprocessing (zerotts.cloning.prepare_reference, through 24 kHz and
back up to 48 kHz) is the same on both paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MOSS_TOKENIZER_REPO_ID = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
# trust_remote_code runs the repo's Python, so it is pinned: a new upstream
# commit is reviewed before it runs here.
MOSS_TOKENIZER_REVISION = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"


# ── codec encoder ────────────────────────────────────────────────────────────

class TorchMossEncoder:
    """Waveform -> discrete RVQ codes, on a torch device.

    Args:
        device: the torch device to run on.
        model_id / revision: the PyTorch MOSS tokenizer to load.
        local_files_only: do not touch the network.
    """

    def __init__(self, device: torch.device | str, model_id: str = MOSS_TOKENIZER_REPO_ID,
                 revision: str | None = MOSS_TOKENIZER_REVISION,
                 local_files_only: bool = False):
        try:
            from transformers import AutoModel
        except ImportError as e:
            raise ImportError(
                "Voice cloning on a GPU runs the PyTorch MOSS tokenizer, which needs "
                "transformers: pip install \"zerotts[torch]\"") from e

        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(
            model_id, revision=revision, trust_remote_code=True,
            local_files_only=local_files_only).eval().requires_grad_(False).to(self.device)
        cfg = self.model.config
        self.sample_rate = int(self.model.sampling_rate)
        self.num_channels = int(cfg.number_channels)
        self.frame_size = int(cfg.downsample_rate)
        self.frame_rate = self.sample_rate / self.frame_size
        self.num_codebooks = int(cfg.quantizer_kwargs["num_quantizers"])

    @torch.inference_mode()
    def encode_tensor(self, wav_mono, num_quantizers: int | None = None) -> torch.Tensor:
        """(T,) mono at ``sample_rate`` -> (1, T_frames, K) int64 codes, on the device.

        Padded to whole frames and duplicated across the codec's channels, as
        the ONNX encoder does."""
        wav = torch.as_tensor(wav_mono, dtype=torch.float32).reshape(-1).to(self.device)
        remainder = wav.shape[-1] % self.frame_size
        if remainder:
            wav = F.pad(wav, (0, self.frame_size - remainder))
        stereo = wav[None, None, :].expand(1, self.num_channels, -1).contiguous()
        enc = self.model.encode(stereo, num_quantizers=num_quantizers, return_dict=True)
        return enc.audio_codes.permute(1, 2, 0).long()  # (K, 1, T) -> (1, T, K)

    @torch.inference_mode()
    def encode_many(self, wavs: list, num_quantizers: int | None = None) -> list:
        """Several mono clips in one batched pass -> a list of (1, T_i, K) int64
        tensors on the device. Each clip is padded to whole frames as in
        :meth:`encode_tensor`; the batch's own padding is masked by MOSS."""
        stereo = []
        for wav in wavs:
            w = torch.as_tensor(wav, dtype=torch.float32).reshape(-1).to(self.device)
            remainder = w.shape[-1] % self.frame_size
            if remainder:
                w = F.pad(w, (0, self.frame_size - remainder))
            stereo.append(w[None].expand(self.num_channels, -1).contiguous())
        enc = self.model.batch_encode(stereo, num_quantizers=num_quantizers)
        codes, lengths = enc.audio_codes, enc.audio_codes_lengths.tolist()  # (K, B, T)
        return [codes[:, i, :n].T[None].long() for i, n in enumerate(lengths)]

    def encode(self, wav_mono, num_quantizers: int | None = None) -> np.ndarray:
        """Same contract as ``MossCodecEncoder.encode``: a numpy (1, T_frames, K) int64."""
        return self.encode_tensor(wav_mono, num_quantizers).cpu().numpy()


# ── voice encoder ────────────────────────────────────────────────────────────
# Module names match the ``voice_encoder.*`` tensor names in model.safetensors.

class _Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q, kv, key_bias):
        B, Nq, d = q.shape
        H = self.n_heads

        def heads(x):
            return x.view(B, -1, H, d // H).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            heads(self.q_proj(q)), heads(self.k_proj(kv)), heads(self.v_proj(kv)),
            attn_mask=key_bias)
        return self.out_proj(out.transpose(1, 2).reshape(B, Nq, d))


class _SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = _Attention(d_model, n_heads)

    def forward(self, x, key_bias):
        return self.attn(x, x, key_bias)


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, cross: bool):
        super().__init__()
        self.cross = cross
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _Attention(d_model, n_heads) if cross else _SelfAttention(d_model, n_heads)
        self.ln_kv = nn.LayerNorm(d_model) if cross else None
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, kv=None, key_bias=None):
        if self.cross:
            x = x + self.attn(self.ln1(x), self.ln_kv(kv), key_bias)
        else:
            x = x + self.attn(self.ln1(x), key_bias)
        return x + self.mlp(self.ln2(x))


class TorchVoiceEncoder(nn.Module):
    """Reference codes (1, T_ref, K) -> (1, n_voice_queries, d_model) latents.

    The same network as ``onnx/voice_encoder.onnx``: the reference frames are
    embedded with the backbone's audio tables (summed over codebooks), get a
    learned positional bias, go through bidirectional self-attention, and are
    read by learned queries through cross-attention.
    """

    def __init__(self, d_model: int, n_heads: int, n_queries: int, d_ff: int,
                 n_self: int, n_cross: int, max_ref_frames: int):
        super().__init__()
        self.max_ref_frames = max_ref_frames
        self.queries = nn.Parameter(torch.empty(n_queries, d_model))
        self.pos_bias = nn.Parameter(torch.empty(max_ref_frames, d_model))
        self.in_ln = nn.LayerNorm(d_model)
        self.self_blocks = nn.ModuleList(
            [_Block(d_model, n_heads, d_ff, cross=False) for _ in range(n_self)])
        self.cross_blocks = nn.ModuleList(
            [_Block(d_model, n_heads, d_ff, cross=True) for _ in range(n_cross)])
        self.out_ln = nn.LayerNorm(d_model)
        self.out_gain = nn.Parameter(torch.empty(()))
        self.null_voice = nn.Parameter(torch.empty(n_queries, d_model))
        self.audio_embed: torch.Tensor | None = None  # (K, V+1, d), the backbone's

    @torch.inference_mode()
    def forward(self, ref_codes: torch.Tensor, ref_lengths: torch.Tensor | None = None
                ) -> torch.Tensor:
        """(B, T, K) codes -> (B, n_queries, d). ``ref_lengths`` (B,) marks the
        real frames of a padded batch; without it every frame is real."""
        codes = ref_codes[:, :self.max_ref_frames].long()
        B, T, K = codes.shape
        if T == 0:
            raise ValueError("Reference encoded to zero frames — the clip is too short.")
        # Sum over codebooks of each codebook's own table.
        x = self.audio_embed[torch.arange(K, device=codes.device), codes].sum(dim=-2)
        x = self.in_ln(x + self.pos_bias[:T])
        bias = None
        if ref_lengths is not None:
            valid = torch.arange(T, device=codes.device)[None] < ref_lengths.clamp(max=T)[:, None]
            valid[:, 0] = True
            bias = valid[:, None, None, :]  # (B, 1, 1, T): padded frames are not keys
        for blk in self.self_blocks:
            x = blk(x, key_bias=bias)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        for blk in self.cross_blocks:
            q = blk(q, kv=x, key_bias=bias)
        return self.out_ln(q) * self.out_gain


def load_voice_encoder(model_dir: str | Path, config: dict, audio_embed: torch.Tensor,
                       device: torch.device, weights_file: str = "model.safetensors"
                       ) -> TorchVoiceEncoder:
    """The voice encoder from ``model.safetensors``, sharing ``audio_embed``
    (the backbone's (K, V+1, d) tables) rather than loading a second copy."""
    from safetensors import safe_open

    prefix = "voice_encoder."
    with safe_open(str(Path(model_dir) / weights_file), framework="pt") as f:
        state = {name[len(prefix):]: f.get_tensor(name)
                 for name in f.keys() if name.startswith(prefix)}  # noqa: SIM118
    if not state:
        raise FileNotFoundError(f"{weights_file} has no voice_encoder.* tensors")

    def count(kind):
        return len({n.split(".")[1] for n in state if n.startswith(f"{kind}.")})

    with torch.device("meta"):
        enc = TorchVoiceEncoder(
            d_model=int(config["d_model"]), n_heads=int(config["n_heads"]),
            n_queries=state["queries"].shape[0], d_ff=state["self_blocks.0.mlp.0.weight"].shape[0],
            n_self=count("self_blocks"), n_cross=count("cross_blocks"),
            max_ref_frames=state["pos_bias"].shape[0])
    enc.load_state_dict(state, strict=True, assign=True)
    enc = enc.eval().requires_grad_(False).to(device)
    enc.audio_embed = audio_embed
    return enc
