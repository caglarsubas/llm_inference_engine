"""Authenticated gateway routes for the configured loopback generation workers."""

from functools import cache

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..auth import Identity, require_identity
from ..config import settings
from ..media_worker import ImageRequest, VideoRequest, parse_request, requires_governed_serving
from ..portfolio import load_portfolio
from ..schemas import ModelInfo, UnavailableModel
from . import _model_routing
from .state import app_state

router = APIRouter()
IMAGE_PATH = "/v1/images/generations"
VIDEO_PATH = "/v1/videos/generations"


@cache
def _worker_models():
    return {
        entry.local_worker.generation_endpoint: entry
        for entry in load_portfolio().entries
        if entry.local_worker is not None
    }


def _ports():
    return {IMAGE_PATH: settings.media_image_worker_port, VIDEO_PATH: settings.media_video_worker_port}


def _media_allowed():
    return (
        settings.auth_enabled
        and not requires_governed_serving()
        and app_state.model_routing_runtime.policy is None
        and app_state.model_plane_runtime_control is None
        and app_state.guardrail is None
    )


def _worker_headers():
    path = settings.media_worker_token_file
    try:
        token = path.read_text(encoding="ascii").strip() if path else ""
    except (OSError, UnicodeError):
        token = ""
    if not token or not token.isprintable() or " " in token:
        raise HTTPException(503, "media worker credentials unavailable")
    return {"Authorization": f"Bearer {token}"}


def discover_workers() -> tuple[list[ModelInfo], list[UnavailableModel]]:
    """Probe the configured workers during the gateway's background catalog refresh."""
    available = []
    unavailable = []
    ports = _ports()
    if not any(ports.values()) or not _media_allowed():
        return available, unavailable
    with httpx.Client(trust_env=False, timeout=2) as client:
        for endpoint, port in ports.items():
            if port is None:
                continue
            entry = _worker_models()[endpoint]
            fields = dict(id=entry.id, endpoint=endpoint, backend="media_worker", format="diffusion")
            tasks = [task for task in entry.tasks if task in {"text-to-image", "text-to-video", "image-to-video"}]
            try:
                if port == settings.port:
                    raise ValueError("worker points at gateway")
                response = client.get(f"http://127.0.0.1:{port}/v1/models", headers=_worker_headers())
                response.raise_for_status()
                rows = response.json()["data"]
                if not any(row["id"] == entry.id and row["endpoint"] == endpoint
                           and set(row["tasks"]) == set(tasks) for row in rows):
                    raise ValueError("worker does not serve configured model and tasks")
            except (httpx.HTTPError, HTTPException, KeyError, TypeError, ValueError):
                unavailable.append(UnavailableModel(**fields, reason="media_worker_unavailable"))
            else:
                available.append(ModelInfo(**fields, tasks=tasks, tool_calling_mode="unsupported"))
    return available, unavailable


def _request_schema(schema):
    return {"requestBody": {"required": True, "content": {
        "application/json": {"schema": schema.model_json_schema()}
    }}}


@router.post(IMAGE_PATH, openapi_extra=_request_schema(ImageRequest))
@router.post(VIDEO_PATH, openapi_extra=_request_schema(VideoRequest))
async def generate(request: Request, identity: Identity = Depends(require_identity)) -> Response:
    endpoint = request.scope["route"].path
    port = _ports()[endpoint]
    if port is None or port == settings.port:
        raise HTTPException(503, "media worker is not configured")
    _model_routing.enforce_runtime_control(identity=identity)
    _model_routing.reject_unsupported_governed_workload(identity=identity, workload=endpoint)
    if not _media_allowed():
        raise HTTPException(503, "media generation requires authenticated unrestricted serving")
    try:
        job = await parse_request(request, VideoRequest if endpoint == VIDEO_PATH else ImageRequest)
    except TimeoutError as exc:
        raise HTTPException(408, "media upload timed out") from exc
    expected = _worker_models()[endpoint].id
    if job.model is not None and job.model != expected:
        raise HTTPException(422, "unknown model for this worker")
    job.model = expected
    # One submission only. A retry after a timeout could duplicate a native render.
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(7500, connect=3)) as client:
        try:
            response = await client.post(
                f"http://127.0.0.1:{port}{endpoint}",
                headers=_worker_headers(),
                json=job.model_dump(exclude_none=True),
            )
        except httpx.TimeoutException as exc:
            raise HTTPException(504, "media worker timed out") from exc
        except httpx.RequestError as exc:
            raise HTTPException(503, "media worker unavailable") from exc
    if response.status_code == 429:
        headers = {"Retry-After": response.headers.get("retry-after", "5")}
        raise HTTPException(429, "media worker busy", headers=headers)
    if response.status_code in {408, 413, 415, 422}:
        raise HTTPException(response.status_code, response.json()["detail"])
    if response.status_code != 200 or not response.headers.get("content-type", "").startswith("application/json"):
        raise HTTPException(502, "media worker generation failed")
    return Response(response.content, media_type="application/json")
