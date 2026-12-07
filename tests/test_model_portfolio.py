from importlib import import_module
from pathlib import PurePosixPath

from fastapi.testclient import TestClient

from inference_engine import auth
from inference_engine.config import settings
from inference_engine.main import app
from inference_engine.portfolio import load_portfolio


def test_portfolio_entries_identify_distinct_pinned_artifacts():
    portfolio = load_portfolio()
    assert len({entry.id for entry in portfolio.entries}) == len(portfolio.entries)
    for entry in portfolio.entries:
        assert entry.release <= portfolio.reviewed_on.strftime("%Y-%m")
        assert entry.id.count("/") == 1
        assert bool(entry.ollama_tag) == (entry.integration == "ollama")
        assert entry.model_card.endswith(f"/blob/{entry.revision}/README.md")


def test_curated_releases_have_dated_adoption_and_scoped_quality_evidence():
    portfolio = load_portfolio()
    assert portfolio.popularity_observed_on is not None
    assert portfolio.popularity_observed_on <= portfolio.reviewed_on
    for entry in portfolio.entries:
        assert entry.downloads_30d is not None, entry.id
        assert entry.quality_evidence is not None, entry.id
        observed = entry.popularity_observed_on or portfolio.popularity_observed_on
        assert observed <= portfolio.reviewed_on
        for build in entry.variants:
            assert build.downloads_30d is not None, build.repo_id
            observed = build.popularity_observed_on or portfolio.popularity_observed_on
            assert observed <= portfolio.reviewed_on


def test_distribution_artifacts_are_unique_and_gemma_vision_includes_projectors():
    seen = set()
    gemma_multimodal = set()
    for entry in load_portfolio().entries:
        for variant in entry.variants:
            key = (variant.repo_id, variant.quantization)
            assert key not in seen
            seen.add(key)
            paths = [artifact.path for artifact in variant.files]
            assert len(paths) == len(set(paths))
            assert all(not PurePosixPath(p).is_absolute() and ".." not in PurePosixPath(p).parts
                       for p in paths)
            if entry.family == "Gemma 3" and variant.format == "gguf":
                assert {artifact.role for artifact in variant.files} == {"model", "projector"}
                gemma_multimodal.add(entry.id)
    assert gemma_multimodal == {"google/gemma-3-4b-it", "google/gemma-3-12b-it"}


def test_multimodal_routes_and_complete_downloadable_builds():
    entries = {entry.id: entry for entry in load_portfolio().entries}
    expected_aliases = {
        "Qwen/Qwen2.5-VL-72B-Instruct": "qwen2.5-vl-72b-instruct:openrouter",
        "Qwen/Qwen3-VL-235B-A22B-Instruct": "qwen3-vl-235b-a22b-instruct:openrouter",
        "openbmb/MiniCPM-V-4_5": "minicpm-v-4.5-gguf-q4-k-m:dmr",
    }
    for repo_id, alias in expected_aliases.items():
        assert entries[repo_id].route_aliases == [alias]
    qwen = next(
        v for v in entries["Qwen/Qwen3-VL-8B-Instruct"].variants
        if v.repo_id == "Qwen/Qwen3-VL-8B-Instruct-GGUF" and v.quantization == "Q4_K_M"
    )
    assert {f.path for f in qwen.files} == {
        "Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
    }
    whisper = next(v for v in entries["openai/whisper-small"].variants if v.format == "ctranslate2")
    assert whisper.repo_id == "Systran/faster-whisper-small" and whisper.quantization == "FP16"
    assert {f.path for f in whisper.files} == {
        "config.json", "model.bin", "tokenizer.json", "vocabulary.txt"
    }


def test_portfolio_route_obeys_auth_and_filters_without_loading_models(monkeypatch, request):
    client = TestClient(app)
    request.addfinalizer(auth._reset_for_tests)
    auth._set_keys_for_tests([("portfolio-test-key", "catalog-reader")])
    monkeypatch.setattr(settings, "auth_enabled", True)
    assert client.get("/v1/model-portfolio").status_code == 401
    client.headers["Authorization"] = "Bearer portfolio-test-key"
    response = client.get("/v1/model-portfolio", params={"task": "decision"})
    assert response.status_code == 200
    catalog = response.json()
    assert catalog["popularity_observed_on"] == load_portfolio().popularity_observed_on.isoformat()
    entries = catalog["entries"]
    assert "autogluon/mitra-classifier-2" in {entry["id"] for entry in entries}
    assert all("decision" in entry["tasks"] for entry in entries)
    assert all(entry["quality_evidence"]["source"].startswith("https://") for entry in entries)
    assert all(entry["downloads_30d"] >= 0 for entry in entries)
    assert client.get("/v1/model-portfolio?task=no-such-task").json()["entries"] == []


def test_video_task_filters_and_wan_companion_files(monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", False)
    client = TestClient(app)
    hybrid = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    text_only = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    first_frame = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    for task, included, excluded in [
        ("text-to-video", {hybrid, text_only, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"}, first_frame),
        ("image-to-video", {hybrid, first_frame, "OpenMOSS-Team/MOVA-360p"}, text_only),
    ]:
        response = client.get("/v1/model-portfolio", params={"task": task})
        assert response.status_code == 200
        rows = {entry["id"]: entry for entry in response.json()["entries"]}
        assert included <= rows.keys()
        assert {"MiniMaxAI/MiniMax-H3", "VideoRebirthAI/hyperflow-h3-flash"} <= rows.keys()
        assert excluded not in rows
        assert {entry["license"] for key, entry in rows.items() if key in included} == {"Apache-2.0"}
        build = next(v for v in rows[hybrid]["variants"] if v["quantization"] == "Q4_K_S")
        assert {f["path"] for f in build["files"]} == {
            "Wan2.2-TI2V-5B-Q4_K_S.gguf", "VAE/Wan2.2_VAE.safetensors"
        }
    images = client.get("/v1/model-portfolio", params={"task": "text-to-image"}).json()["entries"]
    assert {
        "Tongyi-MAI/Z-Image-Turbo", "Qwen/Qwen-Image", "black-forest-labs/FLUX.1-schnell",
        "black-forest-labs/FLUX.2-klein-4B", "OpenMOSS-Team/MOSS-Image-SFT",
        "MiniMaxAI/MiniMax-H3-Image", "Qwen/Qwen-Image-2.1",
    } <= {entry["id"] for entry in images}


def test_catalog_publishes_worker_generation_routes(monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", False)
    response = TestClient(app).get("/v1/model-portfolio")
    assert response.status_code == 200
    entries = {e["id"]: e for e in response.json()["entries"] if "local_worker" in e}
    expected = {
        "Tongyi-MAI/Z-Image-Turbo": ("image_app", "/v1/images/generations"),
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ("video_app", "/v1/videos/generations"),
    }
    assert entries.keys() == expected.keys()
    for model_id, (app_name, endpoint) in expected.items():
        entry = entries[model_id]
        assert entry["integration"] == "worker-required"
        worker = entry["local_worker"]
        assert worker == {
            "asgi_app": f"inference_engine.media_worker:{app_name}",
            "generation_endpoint": endpoint,
        }
        module, name = worker["asgi_app"].split(":")
        paths = getattr(import_module(module), name).openapi()["paths"]
        assert "post" in paths[worker["generation_endpoint"]]
        assert "get" in paths["/v1/models"]
