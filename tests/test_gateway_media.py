import json

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_engine import auth
from inference_engine.api import media
from inference_engine.config import settings
from inference_engine.main import app

IMAGE = "Tongyi-MAI/Z-Image-Turbo"
VIDEO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


@pytest.fixture
def gateway(monkeypatch, tmp_path, request):
    monkeypatch.chdir(tmp_path)
    auth._set_keys_for_tests([("client-token", "media-test")])
    request.addfinalizer(auth._reset_for_tests)
    token = tmp_path / "worker-token"
    token.write_text("worker-token\n")
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "media_worker_token_file", token)
    monkeypatch.setattr(settings, "media_image_worker_port", 8095)
    monkeypatch.setattr(settings, "media_video_worker_port", 8096)
    return TestClient(app, headers={"Authorization": "Bearer client-token"})


@pytest.mark.parametrize(("endpoint", "model", "extra"), [
    (media.IMAGE_PATH, IMAGE, {}),
    (media.VIDEO_PATH, VIDEO, {}),
    (media.VIDEO_PATH, VIDEO, {"image": "iVBORw0KGgo=", "model": VIDEO}),
])
def test_gateway_proxies_media_with_worker_identity(gateway, monkeypatch, endpoint, model, extra):
    def upstream(request):
        assert request.headers["authorization"] == "Bearer worker-token"
        assert request.url.host == "127.0.0.1"
        assert request.url.port == (8095 if model == IMAGE else 8096)
        assert request.url.path == endpoint
        payload = json.loads(request.content)
        assert payload["model"] == model
        assert payload["seed"] == 42
        assert payload.get("image") == extra.get("image")
        return httpx.Response(200, json={"model": model, "data": [{"b64_json": "YQ=="}]})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(media.httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(upstream), **kwargs
    ))
    assert gateway.post(endpoint, headers={"Authorization": ""}, json={"prompt": "boat"}).status_code == 401
    assert gateway.post(endpoint, json={"model": "other", "prompt": "boat"}).status_code == 422
    result = gateway.post(endpoint, json={"prompt": "boat", "seed": 42, **extra})
    assert result.status_code == 200, result.content
    assert result.json()["data"] == [{"b64_json": "YQ=="}]
    assert result.headers["x-request-id"]


def test_gateway_preserves_media_admission_and_restricted_serving(gateway, monkeypatch):
    async def busy(*args, **kwargs):
        return httpx.Response(429, headers={"retry-after": "7"})

    monkeypatch.setattr(httpx.AsyncClient, "post", busy)
    response = gateway.post(media.IMAGE_PATH, json={"prompt": "a boat"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    for key, value in [
        ("media_worker_token_file", None),
        ("guardrail_enabled", True),
        ("model_routing_policy_required", True),
        ("model_plane_workload_surface", "onion-model-plane-workload-v1"),
        ("media_image_worker_port", None),
        ("auth_enabled", False),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(settings, key, value)
            assert gateway.post(media.IMAGE_PATH, json={"prompt": "a boat"}).status_code == 503


def test_gateway_discovers_only_matching_reachable_workers(gateway, monkeypatch):
    def upstream(request):
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer worker-token"
        data = [{"id": IMAGE, "endpoint": media.IMAGE_PATH, "tasks": ["text-to-image"]}]
        return httpx.Response(200, json={"data": data})

    client_class = httpx.Client
    monkeypatch.setattr(media.httpx, "Client", lambda **kwargs: client_class(
        transport=httpx.MockTransport(upstream), **kwargs
    ))
    for endpoint in ("/v1/models", "/v1/models.data"):
        listing = gateway.get(endpoint).json()
        visible = {item["id"]: item for item in listing["data"]}
        assert visible[IMAGE]["endpoint"] == media.IMAGE_PATH
        assert visible[IMAGE]["tasks"] == ["text-to-image"]
        assert VIDEO not in visible
        assert any(m["id"] == VIDEO for m in listing["unavailable"])
    assert gateway.get(f"/v1/models/{IMAGE}").json()["tasks"] == ["text-to-image"]
