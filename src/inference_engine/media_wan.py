"""Wan 2.2 TI2V-5B with native Metal denoising and optional first-frame conditioning."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from PIL import Image, ImageOps

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
RUNTIME_REVISION = "77b72a2efed78f55de26892c7e909cee001e8b83"
WEIGHTS = (
    (
        "QuantStack/Wan2.2-TI2V-5B-GGUF",
        "57437632ddd08bdcbd1508c866aa22e126ed51d2",
        "Wan2.2-TI2V-5B-Q4_K_S.gguf",
        "ab4195ecd022e57455672771d8ec14c2589efc9ddd6b96c3578fbb326797bdbb",
    ),
    (
        "city96/umt5-xxl-encoder-gguf",
        "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
        "umt5-xxl-encoder-Q4_K_M.gguf",
        "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
    ),
)
NATIVE_WEIGHTS = (
    (
        "Comfy-Org/Wan-2.2",
        "5df3a4a3ed0628002308022198249dbbbd045d09",
        "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e",
    ),
    (
        "city96/umt5-xxl-encoder-gguf",
        "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
        "umt5-xxl-encoder-Q8_0.gguf",
        "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc",
    ),
)
# Negative prompt in the pinned sd-cli TI2V 5B example and Wan's shared inference config.
NATIVE_NEGATIVE_PROMPT = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
FULL_VAE = (
    "Comfy-Org/Wan-2.2",
    "5df3a4a3ed0628002308022198249dbbbd045d09",
    "split_files/vae/wan2.2_vae.safetensors",
    "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156",
)
TINY_VAE = (
    "madebyollin/taehv",
    "9055eee0391548d1787938d040a161cbe396bf98",
    "safetensors/taew2_2.safetensors",
    "b84609b2a133d48434bd9636bfcb44bf05168dc436e2d3cecf26256faa1f5325",
)


Weight = tuple[str, str, str, str]


def _weights(directory: Path, records: tuple[Weight, ...], *, stage: bool = False) -> list[Path]:
    from huggingface_hub import constants, hf_hub_download

    offline = not stage or constants.HF_HUB_OFFLINE
    paths = []
    for repo_id, revision, filename, digest in records:
        path = directory / Path(filename).name
        if not path.is_file() and repo_id == TINY_VAE[0]:
            if offline:
                raise FileNotFoundError(f"Missing local Wan codec {path}. Stage weights first.")
            # The codec author distributes the weights directly in the GitHub repository.
            url = f"https://raw.githubusercontent.com/{repo_id}/{revision}/{filename}"
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as work:
                staged = Path(work) / path.name
                with urlopen(url, timeout=120) as response, staged.open("wb") as out:
                    shutil.copyfileobj(response, out)
                with staged.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise RuntimeError("TAEHV download failed SHA-256 verification.")
                staged.replace(path)
        elif not path.is_file():
            path = Path(
                hf_hub_download(repo_id, filename, revision=revision, local_files_only=offline)
            )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Wan weight failed SHA-256 verification: {filename}")
        paths.append(path)
    return paths


class WanVideo:
    def __init__(
        self,
        cli: str,
        ffmpeg: str,
        weights: list[Path],
        codec: Weight,
        core: tuple[Weight, ...] = WEIGHTS,
        profile: str = "native",
    ):
        self.cli = cli
        self.ffmpeg = ffmpeg
        self.weights = weights
        self.tiny_vae = codec == TINY_VAE
        self.guidance = 6.0 if profile == "native" else 5.0
        self.negative = NATIVE_NEGATIVE_PROMPT if profile == "native" else ""
        self.metadata = {
            "model": MODEL_ID,
            "revision": "b8fff7315c768468a5333511427288870b2e9635",
            "base_model": "Wan-AI/Wan2.2-TI2V-5B",
            "base_revision": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
            "runtime": "stable-diffusion.cpp Metal",
            "runtime_revision": RUNTIME_REVISION,
            "quantization": (
                "FP16 transformer, Q8_0 UMT5"
                if core == NATIVE_WEIGHTS
                else "Q4_K_S transformer, Q4_K_M UMT5"
            ),
            "sampling_profile": profile,
            "negative_prompt": self.negative,
            "video_autoencoder": "TAEHV Wan2.2" if self.tiny_vae else "Wan2.2 VAE",
            "weights": [
                {"repo_id": repo, "revision": rev, "filename": name, "sha256": digest}
                for repo, rev, name, digest in (*core, codec)
            ],
            "sampler": "euler",
            "flow_shift": 3.0,
            "cfg_scale": self.guidance,
        }

    def generate(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        output: Path,
        image: Image.Image | None = None,
        frames: int | None = None,
        fps: int | None = None,
    ) -> None:
        frames = 17 if frames is None else frames
        fps = 16 if fps is None else fps
        if not (5 <= frames <= 121 and (frames - 1) % 4 == 0 and 1 <= fps <= 30):
            raise ValueError("Wan requires 4n+1 frames (5–121) and 1–30 fps.")
        if (
            min(width, height) < 128
            or max(width, height) > 1280
            or width % 32
            or height % 32
            or width * height > 1280 * 736
        ):
            raise ValueError("Wan sides must be 128–1280, multiples of 32, up to 1280×736 pixels.")
        if not (1 <= steps <= 50 and 0 <= seed < 2**31):
            raise ValueError("Wan requires 1–50 steps and a seed from 0 to 2147483647.")
        if not prompt.strip() or len(prompt) > 16000 or "\0" in prompt:
            raise ValueError("Wan requires a non-empty text prompt of up to 16000 characters.")

        self.metadata.pop("last_run", None)
        with TemporaryDirectory(dir=output.parent) as tmp:
            scratch = Path(tmp).resolve()
            native_video = scratch / "result.avi"
            metrics_path = scratch / "time.txt"
            cli = [
                "/usr/bin/time",
                "-l",
                "-o",
                str(metrics_path),
                self.cli,
                "-M",
                "vid_gen",
                "--diffusion-model",
                str(self.weights[0]),
                "--t5xxl",
                str(self.weights[1]),
                "--taesd" if self.tiny_vae else "--vae",
                str(self.weights[2]),
                "-p",
                prompt,
                "-W",
                str(width),
                "-H",
                str(height),
                "--video-frames",
                str(frames),
                "--fps",
                str(fps),
                "--steps",
                str(steps),
                "--cfg-scale",
                str(self.guidance),
                "--negative-prompt",
                self.negative,
                "--sampling-method",
                "euler",
                "--flow-shift",
                "3",
                "--seed",
                str(seed),
                "--offload-to-cpu",
                "--mmap",
                "--backend",
                "diffusion=metal,vae=metal,te=cpu",
                "--flash-attn",
                "on",
                "-o",
                str(native_video),
            ]
            if not self.tiny_vae:
                cli.extend(
                    [
                        "--temporal-tiling",
                        "--extra-tiling-args",
                        "temporal_tile_frames=4,temporal_decode_frames=2",
                    ]
                )
            conditioning = {}
            if image is not None:
                reference = scratch / "reference.png"
                ImageOps.fit(
                    ImageOps.exif_transpose(image).convert("RGB"),
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                ).save(reference)
                cli.extend(["-i", str(reference)])
                conditioning["conditioning_png_sha256"] = hashlib.sha256(
                    reference.read_bytes()
                ).hexdigest()

            with (scratch / "sd.log").open("wb") as log:
                proc = subprocess.Popen(
                    cli,
                    cwd=scratch,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    status = proc.wait(timeout=7200)
                except BaseException:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise
            if status or not native_video.is_file():
                raise RuntimeError(f"Wan generation failed (sd-cli exit {status}).")
            encoded = scratch / "result.mp4"
            subprocess.run(
                [
                    self.ffmpeg,
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(native_video),
                    "-an",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    "-movflags",
                    "+faststart",
                    str(encoded),
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
            metrics = metrics_path.read_text()
            rss = re.search(r"(\d+)\s+maximum resident set size", metrics)
            footprint = re.search(r"(\d+)\s+peak memory footprint", metrics)
            self.metadata["last_run"] = {
                "mode": "image_to_video" if image is not None else "text_to_video",
                **conditioning,
                "native_peak_rss_bytes": int(rss.group(1)) if rss else None,
                "native_peak_memory_footprint_bytes": int(footprint.group(1))
                if footprint
                else None,
            }
            encoded.replace(output)


def load() -> WanVideo:
    """Verify the pinned runtime and model files before accepting generation requests."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("The Wan Metal worker requires an Apple Silicon host.")
    directory, core, codec, profile = _configuration()
    candidate = os.environ.get("WAN_SD_CLI")
    cli = shutil.which(candidate or str(directory / "bin" / "sd-cli"))
    if cli is None and not candidate:
        cli = shutil.which("sd-cli")
    ffmpeg = shutil.which("ffmpeg")
    if not cli or not ffmpeg:
        raise RuntimeError("Install FFmpeg and set WAN_SD_CLI to the pinned Metal sd-cli.")
    version = subprocess.run(
        [cli, "--version"], check=True, capture_output=True, text=True, timeout=10
    )
    if RUNTIME_REVISION[:7] not in version.stdout + version.stderr:
        raise RuntimeError(f"Build stable-diffusion.cpp at {RUNTIME_REVISION}.")
    return WanVideo(cli, ffmpeg, _weights(directory, (*core, codec)), codec, core, profile)


def _configuration() -> tuple[Path, tuple[Weight, ...], Weight, str]:
    directory = Path(
        os.environ.get("WAN_MODEL_DIR", "~/.cache/inference_engine/wan22")
    ).expanduser()
    codec_name = os.environ.get("WAN_VIDEO_AUTOENCODER", "taehv")
    if codec_name not in {"taehv", "full"}:
        raise ValueError("Set WAN_VIDEO_AUTOENCODER to taehv or full.")
    codec = TINY_VAE if codec_name == "taehv" else FULL_VAE
    precision = os.environ.get("WAN_PRECISION", "q4")
    if precision not in {"q4", "fp16"}:
        raise ValueError("Set WAN_PRECISION to q4 or fp16.")
    core = NATIVE_WEIGHTS if precision == "fp16" else WEIGHTS
    profile = os.environ.get("WAN_SAMPLING_PROFILE", "native")
    if profile not in {"native", "baseline"}:
        raise ValueError("Set WAN_SAMPLING_PROFILE to native or baseline.")
    return directory.resolve(), core, codec, profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage and verify Wan weights for offline serving."
    )
    parser.add_argument("--stage", action="store_true", required=True)
    parser.parse_args()
    directory, core, codec, profile = _configuration()
    for path in _weights(directory, (*core, codec), stage=True):
        print(path)
