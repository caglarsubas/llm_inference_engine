"""Offline Z-Image-Turbo text-to-image generation using MFLUX on Apple Silicon."""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mflux.models.z_image.variants.z_image import ZImage
    from PIL import Image


MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
MODEL_REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
ARTIFACT_ID = "mflux-community/z-image-turbo-mflux-q4"
ARTIFACT_REVISION = "f427e257d8e6ffa03edd4d9ac554a05809da456c"

# snapshot_download in offline mode may return a partially populated snapshot.
_REQUIRED_FILES = (
    "text_encoder/0.safetensors",
    "text_encoder/1.safetensors",
    "text_encoder/model.safetensors.index.json",
    "transformer/0.safetensors",
    "transformer/1.safetensors",
    "transformer/model.safetensors.index.json",
    "vae/0.safetensors",
    "vae/model.safetensors.index.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
)


class ZImageWorker:
    def __init__(self, pipeline: ZImage):
        self.pipeline = pipeline
        self.metadata = {
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "artifact_id": ARTIFACT_ID,
            "artifact_revision": ARTIFACT_REVISION,
            "backend": "mflux",
            "backend_version": version("mflux"),
            "mlx_version": version("mlx"),
            "quantization": "MLX 4-bit",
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
        import resource

        import mlx.core as mx

        if image is not None or frames is not None or fps is not None:
            raise ValueError("Z-Image-Turbo accepts a text prompt for a single image")
        if min(width, height) < 16 or width % 16 or height % 16:
            raise ValueError("Z-Image-Turbo dimensions must be positive multiples of 16")
        mx.reset_peak_memory()
        result = self.pipeline.generate_image(
            prompt=prompt, width=width, height=height, seed=seed, num_inference_steps=steps
        )
        result.image.save(output, format="PNG")
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.metadata["last_run"] = {
            "mlx_peak_allocated_bytes": mx.get_peak_memory(),
            "scope": "MLX active allocations during generation, including resident weights",
            "process_peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024,
            "process_peak_rss_scope": "worker process lifetime through PNG encoding",
        }


def load() -> ZImageWorker:
    from huggingface_hub import snapshot_download
    from mflux.models.z_image.variants.z_image import ZImage

    snapshot = Path(
        snapshot_download(
            ARTIFACT_ID,
            revision=ARTIFACT_REVISION,
            allow_patterns=list(_REQUIRED_FILES),
            local_files_only=True,
        )
    )
    missing = [name for name in _REQUIRED_FILES if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete {ARTIFACT_ID}@{ARTIFACT_REVISION}: {', '.join(missing)}"
        )
    return ZImageWorker(ZImage(model_path=str(snapshot)))
