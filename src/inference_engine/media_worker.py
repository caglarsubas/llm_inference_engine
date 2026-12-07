"""Authenticated, single-process local workers for image and video generation."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .auth import load_keys, require_identity
from .config import settings

MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_BODY_BYTES = 4 * ((MAX_INPUT_BYTES + 2) // 3) + 32768


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str | None = None
    prompt: str = Field(min_length=1, max_length=4096)
    width: int = Field(default=512, ge=256, le=1024, multiple_of=16)
    height: int = Field(default=512, ge=256, le=1024, multiple_of=16)
    steps: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default_factory=lambda: secrets.randbits(31), ge=0, lt=2**31)


class VideoRequest(ImageRequest):
    width: int = Field(default=832, ge=256, le=1280, multiple_of=32)
    height: int = Field(default=480, ge=256, le=1280, multiple_of=32)
    steps: int = Field(default=30, ge=1, le=50)
    frames: int = Field(default=33, ge=5, le=81)
    fps: int = Field(default=12, ge=1, le=30)
    image: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_video_shape(self):
        if self.frames % 4 != 1 or self.width * self.height > 1280 * 720:
            raise ValueError("expected 4n+1 frames and at most 921600 pixels per frame")
        return self


def decode_image(value: str):
    from PIL import Image, UnidentifiedImageError

    try:
        data = base64.b64decode(value, validate=True)
        if len(data) > MAX_INPUT_BYTES:
            raise HTTPException(413, "conditioning image exceeds 4 MiB")
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as frame:
            if frame.width * frame.height > 4096**2 or getattr(frame, "is_animated", False):
                raise ValueError("unsupported image size or animation")
            return frame.convert("RGB")
    except (
        OSError,
        ValueError,
        binascii.Error,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as exc:
        raise HTTPException(422, "expected a base64-encoded single PNG or JPEG") from exc


async def parse_request(request, schema):
    if request.headers.get("content-type", "").split(";")[0].lower() != "application/json":
        raise HTTPException(415, "expected application/json")
    body = bytearray()
    async with asyncio.timeout(60):
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                raise HTTPException(413, "media request exceeds size limit")
            body.extend(chunk)
    try:
        return schema.model_validate_json(body)
    except ValidationError as exc:
        # Validation errors can contain the entire uploaded image or prompt.
        raise HTTPException(
            422, exc.errors(include_input=False, include_context=False, include_url=False)
        ) from exc


def render(backend, job):
    video = isinstance(job, VideoRequest)
    image = decode_image(job.image) if video and job.image is not None else None
    with TemporaryDirectory(prefix="inference-media-") as directory:
        output = Path(directory) / ("video.mp4" if video else "image.png")
        started = time.perf_counter()
        backend.generate(
            prompt=job.prompt,
            width=job.width,
            height=job.height,
            steps=job.steps,
            seed=job.seed,
            output=output,
            image=image,
            frames=job.frames if video else None,
            fps=job.fps if video else None,
        )
        elapsed = time.perf_counter() - started
        data = output.read_bytes()
        if not data:
            raise RuntimeError("generation returned empty media")
    return {
        "model": job.model,
        "seed": job.seed,
        "task": ("image-to-video" if image is not None else "text-to-video")
        if video
        else "text-to-image",
        "generation_seconds": round(elapsed, 3),
        "backend": dict(backend.metadata),
        "data": [
            {
                "mime_type": "video/mp4" if video else "image/png",
                "b64_json": base64.b64encode(data).decode("ascii"),
            }
        ],
    }


def requires_governed_serving() -> bool:
    return (
        settings.model_routing_policy_required
        or settings.model_routing_policy_file.exists()
        or settings.model_routing_last_known_good_file.exists()
        or settings.model_plane_workload_surface != "unrestricted"
        or settings.model_plane_runtime_control_enabled
        or settings.guardrail_enabled
        or bool(settings.guardrail_endpoint.strip())
    )


def create_app(module_name: str, video: bool) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if not settings.auth_enabled:
            raise RuntimeError("media workers require AUTH_ENABLED=true")
        if requires_governed_serving():
            raise RuntimeError("media workers require an unrestricted standalone deployment")
        load_keys()
        module = import_module(module_name, __package__)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="media") as pool:
            app.state.backend = await asyncio.get_running_loop().run_in_executor(pool, module.load)
            app.state.model_id = module.MODEL_ID
            app.state.pool = pool
            app.state.busy = asyncio.Lock()
            yield

    app = FastAPI(
        title="Local video generation" if video else "Local image generation",
        lifespan=lifespan,
        dependencies=[Depends(require_identity)],
    )
    schema = VideoRequest if video else ImageRequest
    path = "/v1/videos/generations" if video else "/v1/images/generations"

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": app.state.model_id,
                    "endpoint": path,
                    "tasks": ["text-to-video", "image-to-video"] if video else ["text-to-image"],
                }
            ],
        }

    @app.post(
        path,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": schema.model_json_schema()}},
            }
        },
    )
    async def generate(request: Request):
        busy = app.state.busy
        if busy.locked():
            raise HTTPException(429, "media worker busy", headers={"Retry-After": "5"})
        await busy.acquire()
        try:
            job = await parse_request(request, schema)
            if not job.prompt.strip() or "\0" in job.prompt:
                raise HTTPException(422, "expected a nonempty prompt without NUL characters")
            if job.model is not None and job.model != app.state.model_id:
                raise HTTPException(422, "unknown model for this worker")
            job.model = app.state.model_id
            future = asyncio.get_running_loop().run_in_executor(
                app.state.pool, render, app.state.backend, job
            )
        except TimeoutError as exc:
            busy.release()
            raise HTTPException(408, "media upload timed out") from exc
        except BaseException:
            busy.release()
            raise
        # Keep admission closed until the native render finishes even on client cancellation.
        future.add_done_callback(lambda _: busy.release())
        return await asyncio.shield(future)

    return app


image_app = create_app(".media_z_image", video=False)
video_app = create_app(".media_wan", video=True)
