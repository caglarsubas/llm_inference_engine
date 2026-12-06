import base64
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from inference_engine import media_worker as media


class RecordingBackend:
    def __init__(self):
        self.metadata = {"runtime": "test"}
        self.calls = []
        self.started = threading.Event()
        self.proceed = threading.Event()
        self.proceed.set()

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        self.started.set()
        assert self.proceed.wait(5)
        kwargs["output"].write_bytes(b"rendered")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps([{"key": "local-test-key", "tenant": "test"}]))
    monkeypatch.setattr(media.settings, "auth_enabled", True)
    monkeypatch.setattr(media.settings, "auth_keys_file", keys)
    backend = RecordingBackend()
    monkeypatch.setattr(
        media, "import_module", lambda *_: SimpleNamespace(MODEL_ID="pinned", load=lambda: backend)
    )
    return backend


HEADERS = {"Authorization": "Bearer local-test-key"}
VIDEO = "/v1/videos/generations"
IMAGE = "/v1/images/generations"


def test_media_route_defaults_and_model_isolation(worker):
    with TestClient(media.image_app) as client:
        assert client.post(IMAGE, json={"prompt": "hi"}).status_code == 401
        assert client.get("/v1/models", headers=HEADERS).json()["data"][0]["tasks"] == [
            "text-to-image"
        ]
        assert client.post(VIDEO, headers=HEADERS, json={"prompt": "hi"}).status_code == 404
        assert (
            client.post(IMAGE, headers=HEADERS, json={"prompt": "hi", "model": "other"}).status_code
            == 422
        )
        response = client.post(IMAGE, headers=HEADERS, json={"prompt": "hi", "seed": 0}).json()
        assert (response["model"], response["seed"], response["task"]) == (
            "pinned",
            0,
            "text-to-image",
        )
        assert base64.b64decode(response["data"][0]["b64_json"]) == b"rendered"
        assert len(worker.calls) == 1
        call = worker.calls[0]
        assert (call["width"], call["steps"], call["image"]) == (512, 8, None)


def test_real_conditioning_image_reaches_backend(worker):
    with TestClient(media.video_app, headers=HEADERS) as client:
        text_only = client.post(VIDEO, json={"prompt": "move", "model": "pinned"}).json()
        assert text_only["task"] == "text-to-video"
        assert worker.calls[0]["image"] is None
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        conditioned = client.post(VIDEO, json={"prompt": "move", "image": encoded}).json()
        assert conditioned["task"] == "image-to-video"
        assert worker.calls[1]["image"].getpixel((0, 0)) == (255, 0, 0)
        for bad in ("", "not-valid-base64", base64.b64encode(b"not an image").decode()):
            assert client.post(VIDEO, json={"prompt": "move", "image": bad}).status_code == 422
        assert len(worker.calls) == 2


def test_video_validation_before_generation(worker, monkeypatch):
    with TestClient(media.video_app, headers=HEADERS) as client:
        for invalid in (
            {"frames": 6},
            {"width": 260},
            {"width": 1280, "height": 1280},
            {"seed": -1},
            {"seed": True},
            {"fps": 0},
            {"prompt": "   "},
            {"prompt": "bad\0"},
            {"steps": 51},
            {"unrecognized": True},
        ):
            response = client.post(VIDEO, json={"prompt": "test", **invalid})
            assert response.status_code == 422, response.text
        assert client.post(VIDEO, content=b"test").status_code == 415
        monkeypatch.setattr(media, "MAX_BODY_BYTES", 12)
        assert client.post(VIDEO, json={"prompt": "long prompt"}).status_code == 413
        assert not worker.calls


def test_busy_worker_refuses_concurrent_generation(worker):
    worker.proceed.clear()
    with TestClient(media.image_app, headers=HEADERS) as client, ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, IMAGE, json={"prompt": "first"})
        try:
            assert worker.started.wait(5)
            assert client.post(IMAGE, json={"prompt": "second"}).status_code == 429
        finally:
            worker.proceed.set()
        assert pending.result().status_code == 200
        assert client.post(IMAGE, json={"prompt": "third"}).status_code == 200


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("model_routing_policy_required", True),
        ("guardrail_enabled", True),
        ("guardrail_endpoint", "http://localhost:9000"),
    ],
)
def test_worker_rejects_restricted_deployment(worker, monkeypatch, setting, value):
    monkeypatch.setattr(media.settings, setting, value)
    with pytest.raises(RuntimeError, match="unrestricted"), TestClient(media.image_app):
        pass


def test_worker_requires_authentication_enabled(worker, monkeypatch):
    monkeypatch.setattr(media.settings, "auth_enabled", False)
    with pytest.raises(RuntimeError, match="AUTH_ENABLED"), TestClient(media.video_app):
        pass


def test_render_result_preserves_backend_measurements():
    backend = RecordingBackend()
    backend.metadata["last_run"] = {"peak_rss": 100}
    result = media.render(backend, media.ImageRequest(prompt="test", model="pinned"))
    backend.metadata["last_run"] = {"peak_rss": 200}
    assert result["backend"]["last_run"]["peak_rss"] == 100
