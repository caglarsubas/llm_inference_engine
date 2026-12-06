import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from PIL import Image

from inference_engine import media_wan as wan


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("codec", [wan.TINY_VAE, wan.FULL_VAE], ids=["tiny", "full"])
def test_native_video_conditioning_and_codec(tmp_path, monkeypatch, conditioned, codec):
    weights = [tmp_path / Path(record[2]).name for record in (*wan.WEIGHTS, codec)]
    profile = "baseline" if codec == wan.TINY_VAE else "native"
    worker = wan.WanVideo("sd-cli", "ffmpeg", weights, codec, profile=profile)
    input_digest = None

    def run_sd(command, **kwargs):
        nonlocal input_digest
        assert command[command.index("--diffusion-model") + 1] == str(weights[0])
        assert command[command.index("--t5xxl") + 1] == str(weights[1])
        codec_flag, other = ("--taesd", "--vae") if codec == wan.TINY_VAE else ("--vae", "--taesd")
        assert command[command.index(codec_flag) + 1] == str(weights[2])
        assert other not in command
        assert command[command.index("--negative-prompt") + 1] == (
            wan.NATIVE_NEGATIVE_PROMPT if profile == "native" else ""
        )
        assert float(command[command.index("--cfg-scale") + 1]) == (
            6.0 if profile == "native" else 5.0
        )
        assert ("--temporal-tiling" in command) == (codec == wan.FULL_VAE)
        assert ("-i" in command) == conditioned
        if conditioned:
            source = Path(command[command.index("-i") + 1])
            with Image.open(source) as prepared:
                assert prepared.size == (320, 192)
                assert prepared.mode == "RGB"
            input_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        Path(command[command.index("-o", command.index("sd-cli")) + 1]).write_bytes(b"AVI")
        Path(command[command.index("-o") + 1]).write_text(
            "100 maximum resident set size\n50 peak memory footprint\n"
        )
        return SimpleNamespace(wait=lambda timeout: 0)

    def run_ffmpeg(command, **kwargs):
        assert Path(command[command.index("-i") + 1]).read_bytes() == b"AVI"
        Path(command[-1]).write_bytes(b"MP4")

    monkeypatch.setattr(wan.subprocess, "Popen", run_sd)
    monkeypatch.setattr(wan.subprocess, "run", run_ffmpeg)
    output = tmp_path / "result.mp4"
    worker.generate(
        prompt="A rolling ball",
        width=320,
        height=192,
        steps=4,
        seed=42,
        frames=5,
        fps=12,
        output=output,
        image=Image.new("RGBA", (75, 47), "red") if conditioned else None,
    )
    assert output.read_bytes() == b"MP4"
    metrics = worker.metadata["last_run"]
    assert metrics["mode"] == ("image_to_video" if conditioned else "text_to_video")
    assert metrics.get("conditioning_png_sha256") == input_digest
    assert metrics["native_peak_rss_bytes"] == 100
    assert metrics["native_peak_memory_footprint_bytes"] == 50


@pytest.mark.parametrize("stage,offline", [(False, False), (True, True)])
def test_missing_tiny_weights_never_fetched_during_startup_or_offline(
    tmp_path, monkeypatch, stage, offline
):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setattr(wan, "urlopen", lambda *a, **kw: pytest.fail("Unexpected GitHub request"))
    with pytest.raises(FileNotFoundError, match="Stage weights"):
        wan._weights(tmp_path, (wan.TINY_VAE,), stage=stage)


def test_startup_loads_pinned_hub_weights_from_local_files_only(tmp_path, monkeypatch):
    import huggingface_hub

    artifact = tmp_path / "fixture.gguf"
    artifact.write_bytes(b"verified")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    record = ("test/weights", "a" * 40, "nested/canonical.gguf", digest)

    def local_download(repository, filename, **kwargs):
        assert (repository, kwargs["revision"], filename) == record[:3]
        assert kwargs["local_files_only"] is True
        return str(artifact)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", local_download)
    assert wan._weights(tmp_path, (record,)) == [artifact]
    artifact.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256"):
        wan._weights(tmp_path, (record,))


def test_efficient_native_default_and_pinned_upstream_precision_option(monkeypatch):
    for key in ("WAN_VIDEO_AUTOENCODER", "WAN_SAMPLING_PROFILE", "WAN_PRECISION"):
        monkeypatch.delenv(key, raising=False)
    assert wan._configuration()[1:] == (wan.WEIGHTS, wan.TINY_VAE, "native")
    monkeypatch.setenv("WAN_VIDEO_AUTOENCODER", "full")
    monkeypatch.setenv("WAN_PRECISION", "fp16")
    _, weights, codec, profile = wan._configuration()
    backend = wan.WanVideo("sd-cli", "ffmpeg", [], codec, weights, profile)
    assert backend.metadata["quantization"] == "FP16 transformer, Q8_0 UMT5"
    assert [r["sha256"] for r in backend.metadata["weights"]] == [
        r[3] for r in (*wan.NATIVE_WEIGHTS, wan.FULL_VAE)
    ]
