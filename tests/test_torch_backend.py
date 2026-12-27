"""The PyTorch engine against the ONNX graphs it stands in for."""

import sys

import numpy as np
import pytest

from zerotts import hub
from zerotts.synthesizer import resolve_device

# ── device selection: no weights, and no torch, needed ───────────────────────


def test_cpu_does_not_import_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == "cpu"


def test_cuda_without_torch_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"zerotts\[torch\]"):
        resolve_device("cuda")


def test_cuda_without_a_gpu_is_an_error(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        resolve_device("cuda")
    assert resolve_device("auto") == "cpu"


def test_auto_takes_the_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda:1") == "cuda:1"


def test_a_gpu_index_past_the_last_is_an_error(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match=r"only 1 CUDA GPU \(cuda:0\)"):
        resolve_device("cuda:1")


def test_model_without_torch_weights_says_so(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "null_voice_emb.npy").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="ONNX only"):
        hub.load_config(tmp_path, weights="torch")


# ── parity ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module", params=["cpu", "mps", "cuda"])
def torch_tts(model_path, request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU")
    from zerotts import ZeroTTS
    from zerotts.torch_backend import TorchEngine

    model_dir = hub.resolve_model_dir(model_path, weights="torch")
    if not (model_dir / hub.TORCH_WEIGHTS_FILE).exists():
        pytest.skip(f"this model has no {hub.TORCH_WEIGHTS_FILE}")
    if request.param == "cuda":
        return ZeroTTS(model_dir, device="cuda")
    # device="cpu" means ONNX, so for torch on the CPU the engine is put in place.
    tts = ZeroTTS.from_pretrained(model_path)
    tts._torch = TorchEngine(model_dir, tts.config, request.param)
    return tts


def _frames(tts, text, voice, seed, **kwargs):
    np.random.seed(seed)
    return np.stack(list(tts._generate_frames(
        text, 4, 400, voice_emb=tts.resolve_voice(voice), **kwargs)))


@pytest.mark.model
def test_first_hidden_state_matches_onnx(tts, torch_tts):
    ids = tts.tokenizer("Hôm nay trời đẹp quá.")[None, :].astype(np.int64)
    lengths = np.array([ids.shape[1]], dtype=np.int64)
    voice = np.concatenate([tts.resolve_voice("maichi"), tts.null_voice_emb])
    expected = tts._prefix_step_init(ids, lengths, voice)[0]
    actual = torch_tts._prefix_step_init(ids, lengths, voice)[0].cpu().numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-3)


@pytest.mark.model
@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
def test_same_seed_samples_the_same_codes_as_onnx(tts, torch_tts, cfg_scale):
    """Rounding can flip a draw that lands on a CDF boundary, and every later
    frame then differs, so this compares the opening second and not the whole
    utterance. A wrong position, mask or head fails on the first frame."""
    text = "Hôm nay trời đẹp quá, mình đi dạo một vòng quanh hồ nhé."
    expected = _frames(tts, text, "maichi", 11, cfg_scale=cfg_scale)
    actual = _frames(torch_tts, text, "maichi", 11, cfg_scale=cfg_scale)
    np.testing.assert_array_equal(actual[:12], expected[:12])


@pytest.mark.model
def test_cache_growth_does_not_change_the_output(torch_tts, monkeypatch):
    from zerotts import torch_backend

    text = "Hôm nay trời đẹp quá, mình đi dạo một vòng quanh hồ nhé."
    expected = _frames(torch_tts, text, "maichi", 5)
    # A fresh slot with room for the prefix only, so the cache (and on a GPU
    # the graphs bound to it) is reallocated several times mid-utterance.
    monkeypatch.setattr(torch_backend, "_INITIAL_CACHE_FRAMES", 1)
    monkeypatch.setattr(torch_backend, "_MIN_CACHE_POSITIONS", 1)
    monkeypatch.setattr(torch_tts._torch, "_free", {})
    np.testing.assert_array_equal(_frames(torch_tts, text, "maichi", 5), expected)
    assert len(expected) > 32


@pytest.mark.model
def test_long_text_grows_the_text_capacity(torch_tts, monkeypatch):
    from zerotts import torch_backend

    text = "Hôm nay trời đẹp quá, mình đi dạo một vòng quanh hồ nhé."
    expected = _frames(torch_tts, text, "maichi", 3)
    monkeypatch.setattr(torch_backend, "_MIN_TEXT_CAPACITY", 1)
    monkeypatch.setattr(torch_tts._torch, "_free", {})
    _frames(torch_tts, "Xin chào.", "maichi", 3)  # a fresh slot, sized for a short text
    np.testing.assert_array_equal(_frames(torch_tts, text, "maichi", 3), expected)


@pytest.mark.model
@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
def test_triton_kernels_match_the_pytorch_path(model_path, cfg_scale):
    """The fused kernels against the plain PyTorch ops they replace, on the GPU."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    from zerotts import ZeroTTS
    from zerotts.torch_backend import kernels_available

    if not kernels_available("cuda"):
        pytest.skip("no Triton")
    model_dir = hub.resolve_model_dir(model_path, weights="torch")
    fast = ZeroTTS(model_dir, device="cuda", warmup=False)
    plain = ZeroTTS(model_dir, device="cuda", warmup=False)
    plain._torch.kernels = None
    text = "Hôm nay trời đẹp quá, mình đi dạo một vòng quanh hồ nhé."
    expected = _frames(plain, text, "maichi", 11, cfg_scale=cfg_scale)
    np.testing.assert_array_equal(
        _frames(fast, text, "maichi", 11, cfg_scale=cfg_scale)[:12], expected[:12])

    # And one step, compared as numbers rather than draws.
    ids = fast.tokenizer(text)[None, :].astype(np.int64)
    voice = fast.resolve_voice("maichi")
    if cfg_scale > 1.0:
        voice = np.concatenate([voice, fast.null_voice_emb])
    hidden = {}
    for name, tts in (("fast", fast), ("plain", plain)):
        h, state = tts._torch.start(ids, voice)
        tts._torch.advance(np.arange(16)[None] * 7, state)
        hidden[name] = state.slot.hidden.cpu().numpy()
    np.testing.assert_allclose(hidden["fast"], hidden["plain"], atol=1e-4)


@pytest.mark.model
def test_torch_codec_matches_onnx(tts):
    """The codec in PyTorch against its ONNX graphs, whole and streamed."""
    torch = pytest.importorskip("torch")
    from zerotts.torch_codec import TorchCodecDecoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = TorchCodecDecoder(tts.model_dir / "onnx" / "codec", device)
    codes = np.random.default_rng(0).integers(0, 1024, (1, 16, 40))
    expected = tts.codec.decode(codes)
    np.testing.assert_allclose(codec.decode(codes), expected, atol=1e-4)
    stream = codec.streaming_decoder()
    chunks = [stream.decode_chunk(codes[:, :, a:b])
              for a, b in [(0, 1), (1, 3), (3, 7), (7, 23), (23, 40)]]
    np.testing.assert_allclose(np.concatenate(chunks, axis=1), expected, atol=1e-4)


@pytest.mark.model
def test_interleaved_utterances_do_not_share_state(torch_tts):
    """Two requests on one loaded model, as a server runs them."""
    expected = _frames(torch_tts, "Xin chào các bạn.", "maichi", 5)
    voice = torch_tts.resolve_voice("maichi")
    np.random.seed(5)
    state = np.random.get_state()
    a = torch_tts._generate_frames("Xin chào các bạn.", 4, 400, voice_emb=voice)
    b = torch_tts._generate_frames("Một câu hoàn toàn khác.", 4, 400, voice_emb=voice)
    got = []
    while True:
        np.random.set_state(state)
        frame = next(a, None)
        state = np.random.get_state()
        if frame is None:
            break
        got.append(frame)
        next(b, None)
    np.testing.assert_array_equal(np.stack(got), expected)


@pytest.mark.model
def test_synthesize_and_stream(torch_tts):
    text = "Xin chào các bạn."
    np.random.seed(7)
    batch = torch_tts.synthesize(text, voice="maichi")
    np.random.seed(7)
    streamed = np.concatenate(
        [c.reshape(-1) for c in torch_tts.synthesize_stream(text, voice="maichi")])
    assert streamed.shape[0] == batch.shape[1]
    assert np.isfinite(batch).all() and np.abs(batch).max() > 1e-3
