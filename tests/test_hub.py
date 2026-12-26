"""How the model repo is contacted. Runs offline: the Hub client is stubbed."""

import shutil

import huggingface_hub
import numpy as np
import pytest

from zerotts import hub


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Records (function, kwargs) in place of any network access."""
    log = []

    def hf_hub_download(**kw):
        log.append(("file", kw))
        return str(tmp_path / kw["filename"])

    def snapshot_download(**kw):
        log.append(("snapshot", kw))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return log


def test_every_load_checks_config_on_the_branch(calls):
    """The Hub's download counter only sees config.json requests, and only a
    branch name — not a resolved commit — makes the client send one when the
    file is already cached."""
    hub.resolve_model_dir()
    kind, kw = calls[0]
    assert (kind, kw["filename"], kw["revision"]) == ("file", "config.json", "main")
    assert kw["repo_id"] == hub.DEFAULT_REPO_ID
    assert calls[1][0] == "snapshot"


def test_config_check_uses_the_same_cache_and_revision(calls, tmp_path):
    hub.resolve_model_dir("someone/fork", revision="dev", cache_dir=str(tmp_path))
    for _kind, kw in calls:
        assert (kw["repo_id"], kw["revision"], kw["cache_dir"]) == (
            "someone/fork", "dev", str(tmp_path))


def test_local_files_only_sends_no_config_check(calls):
    hub.resolve_model_dir(local_files_only=True)
    assert [kind for kind, _ in calls] == ["snapshot"]


def test_local_directory_never_touches_the_hub(calls, tmp_path):
    assert hub.resolve_model_dir(tmp_path) == tmp_path
    assert calls == []


def test_failed_config_check_does_not_block_a_cached_model(calls, monkeypatch, tmp_path):
    def offline(**_kw):
        raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    assert hub.resolve_model_dir() == tmp_path


def test_default_download_leaves_out_the_voice_encoder(calls):
    from huggingface_hub.utils import filter_repo_objects

    hub.resolve_model_dir()
    kw = calls[-1][1]
    files = ["config.json", "onnx/prefix_step.onnx", hub.VOICE_ENCODER_FILE]
    kept = list(filter_repo_objects(files, allow_patterns=kw["allow_patterns"],
                                    ignore_patterns=kw["ignore_patterns"]))
    assert kept == ["config.json", "onnx/prefix_step.onnx"]


@pytest.mark.model
def test_codec_loads_when_its_files_link_to_different_directories(model_path, tmp_path):
    """The layout of a Hugging Face cache, which onnxruntime 1.24 to 1.31 reject
    for a graph that opens its weights file itself."""
    from zerotts.codec import MossCodecDecoder

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for i, file in enumerate((hub.resolve_model_dir(model_path) / "onnx" / "codec").iterdir()):
        blob = tmp_path / "blobs" / str(i) / file.name
        blob.parent.mkdir(parents=True)
        shutil.copyfile(file, blob)
        (snapshot / file.name).symlink_to(blob)
    codec = MossCodecDecoder(snapshot)
    assert codec.decode(np.zeros((1, codec.num_codebooks, 2), np.int64)).shape == (
        1, 2 * codec.frame_size)


def test_each_runtime_downloads_only_its_own_weights(calls):
    from huggingface_hub.utils import filter_repo_objects

    files = ["config.json", "onnx/prefix_step.onnx", hub.TORCH_WEIGHTS_FILE,
             "onnx/codec/moss_audio_tokenizer_decode_step.onnx", hub.VOICE_ENCODER_FILE]
    kept = {}
    for weights in ("onnx", "torch"):
        hub.resolve_model_dir(weights=weights)
        kw = calls[-1][1]
        kept[weights] = set(filter_repo_objects(
            files, allow_patterns=kw["allow_patterns"], ignore_patterns=kw["ignore_patterns"]))
    common = {"config.json", "onnx/codec/moss_audio_tokenizer_decode_step.onnx"}
    assert kept["onnx"] == common | {"onnx/prefix_step.onnx"}
    assert kept["torch"] == common | {hub.TORCH_WEIGHTS_FILE}
