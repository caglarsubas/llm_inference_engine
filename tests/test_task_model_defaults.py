"""Exercise model selection through the public endpoints and signed routing spine."""

import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from inference_engine import usage_ledger
from inference_engine.api.state import app_state
from inference_engine.config import settings
from inference_engine.evals import PolicyRegistry
from inference_engine.main import app
from inference_engine.model_routing_runtime import ModelRoutingRuntimeState

from .test_model_routing_api import _install_models, _RoutingAdapter, _runtime_state

CHAT = "/v1/chat/completions"
TEXT = {"messages": [{"role": "user", "content": "hello"}]}
IMAGE = {
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this invoice."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            ],
        }
    ]
}
EMBED = {"input": "hello"}
RANK = {"query": "hello", "documents": ["document"]}
CHAT_MODEL = "ministral-3:8b"
VISION_MODEL = "qwen3-vl-8b-instruct-hf:q4_k_m"
BGE_MODEL = "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q8_0"
TOKENIZER = "bge-small-en-v1.5-gguf:Q8_0"
MULTILINGUAL = "qwen3-embedding:0.6b"


class _TokenizerAdapter(_RoutingAdapter):
    def tokenize(self, text, *, add_special_tokens=True):
        return list(text.encode())

    def detokenize(self, tokens):
        return bytes(tokens).decode()


@pytest.fixture
def client(monkeypatch):
    # Exercise shipped defaults even when the developer has local operator overrides.
    for name, field in type(settings).model_fields.items():
        if name == "default_reasoning_max_tokens" or (
            name.startswith("default_") and name.endswith("_model")
        ):
            monkeypatch.setattr(settings, name, field.default)
    monkeypatch.setattr(settings, "auth_enabled", False)
    monkeypatch.setattr(settings, "openrouter_fallback_enabled", False)
    monkeypatch.setattr(app_state, "model_routing_runtime", ModelRoutingRuntimeState())
    monkeypatch.setattr(app_state, "policy_registry", PolicyRegistry([]))
    return TestClient(app)


@pytest.mark.parametrize(
    "path,body,expected",
    [
        (CHAT, TEXT, CHAT_MODEL),
        ("/v1/completions", {"prompt": "hello"}, CHAT_MODEL),
        ("/v1/responses", {"input": "hello"}, CHAT_MODEL),
        (CHAT, IMAGE, VISION_MODEL),
        (CHAT, {**IMAGE, "task": "ocr"}, "glm-ocr:bf16"),
        ("/v1/embeddings", EMBED, BGE_MODEL),
        ("/v1/embeddings", {**EMBED, "task": "multilingual"}, MULTILINGUAL),
        ("/v1/rerank", RANK, BGE_MODEL),
        ("/v1/rerank", {**RANK, "task": "multilingual"}, MULTILINGUAL),
        ("/tokenize", {"prompt": "hi"}, TOKENIZER),
        ("/detokenize", {"tokens": [104, 105]}, TOKENIZER),
    ],
)
def test_omitted_or_explicit_model_reaches_the_selected_backend(
    client, monkeypatch, path, body, expected
):
    explicit = "chosen:1"
    adapter = _TokenizerAdapter("served")
    calls = _install_models(monkeypatch, {expected: adapter, explicit: adapter})
    for request_body, model in [(body, expected), ({**body, "model": explicit}, explicit)]:
        response = client.post(path, json=request_body)
        assert response.status_code == 200, response.text
        assert response.json()["model"] == model
    assert calls == [expected, explicit]


@pytest.mark.parametrize(
    "path,body,setting",
    [
        (CHAT, TEXT, "default_chat_model"),
        (CHAT, IMAGE, "default_vision_model"),
        (CHAT, {**IMAGE, "task": "ocr"}, "default_ocr_model"),
        (CHAT, {**TEXT, "task": "coding"}, "default_coding_model"),
        ("/v1/responses", {"input": "hello", "task": "reasoning"}, "default_reasoning_model"),
        (CHAT, {**TEXT, "task": "classification"}, "default_classification_model"),
        ("/v1/embeddings", EMBED, "default_embedding_model"),
        ("/v1/rerank", RANK, "default_rerank_model"),
        (
            "/v1/embeddings",
            {**EMBED, "task": "multilingual"},
            "default_multilingual_embedding_model",
        ),
        ("/v1/rerank", {**RANK, "task": "multilingual"}, "default_multilingual_rerank_model"),
        ("/tokenize", {"prompt": "hi"}, "default_tokenizer_model"),
        ("/detokenize", {"tokens": [104, 105]}, "default_tokenizer_model"),
    ],
)
def test_operator_can_override_each_task(client, monkeypatch, path, body, setting):
    monkeypatch.setattr(settings, setting, "configured:1")
    calls = _install_models(monkeypatch, {"configured:1": _TokenizerAdapter("served")})
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert calls == ["configured:1"]


def test_streamed_chat_reports_selected_vision_model(client, monkeypatch):
    calls = _install_models(monkeypatch, {VISION_MODEL: _RoutingAdapter("image response")})
    response = client.post(CHAT, json={**IMAGE, "stream": True})
    assert response.status_code == 200, response.text
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert chunks and all(chunk["model"] == VISION_MODEL for chunk in chunks)
    assert calls == [VISION_MODEL]


def test_unknown_explicit_model_does_not_retry_with_task_default(client, monkeypatch):
    calls = _install_models(monkeypatch, {BGE_MODEL: _RoutingAdapter("default")})
    response = client.post("/v1/rerank", json={**RANK, "model": "unknown:1"})
    assert response.status_code == 404
    assert calls == ["unknown:1"]


def test_omission_is_reflected_in_openapi_and_null_is_rejected(client, monkeypatch):
    calls = _install_models(monkeypatch, {})
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for name in (
        "ChatCompletionRequest",
        "CompletionRequest",
        "ResponsesRequest",
        "EmbeddingRequest",
        "RerankRequest",
        "TokenizeRequest",
        "DetokenizeRequest",
    ):
        schema = schemas[name]
        assert "model" in schema["properties"]
        assert "model" not in schema.get("required", [])
    response = client.post(CHAT, json={**TEXT, "model": None})
    assert response.status_code == 422
    assert calls == []


def test_default_obeys_signed_policy_and_binds_usage(client, monkeypatch):
    monkeypatch.setattr(app_state, "model_routing_runtime", _runtime_state())
    monkeypatch.setattr(settings, "model_routing_expected_org_id", "org-golden")
    monkeypatch.setattr(settings, "default_chat_model", "reasoning")
    monkeypatch.setattr(settings, "usage_ledger_enabled", True)
    records = []
    monkeypatch.setattr(usage_ledger.usage_ledger, "submit", records.append)
    calls = _install_models(monkeypatch, {"qwen3:32b": _RoutingAdapter("primary")})

    response = client.post(CHAT, json=TEXT)
    assert response.status_code == 200, response.text
    assert response.json()["model"] == "qwen3:32b"
    assert calls == ["qwen3:32b"]
    (record,) = records
    assert record["route_id"] == "reasoning"
    assert record["requested_model"] == "reasoning"
    assert record["resolved_model"] == "qwen3:32b"

    denial = client.post(CHAT, json={**TEXT, "max_tokens": 4097})
    assert denial.status_code == 400
    assert denial.json()["detail"]["code"] == "output_token_limit_exceeded"
    assert calls == ["qwen3:32b"]


@pytest.mark.parametrize(
    "path,body,method,legacy_limit,override",
    [
        (CHAT, TEXT, "generate", 512, {"max_tokens": 7, "max_completion_tokens": 19}),
        ("/v1/completions", {"prompt": "hello"}, "complete", 128, {"max_tokens": 19}),
        ("/v1/responses", {"input": "hello"}, "generate", 512, {"max_output_tokens": 19}),
    ],
)
def test_reasoning_output_budget_is_opt_in_and_overridable(
    client, monkeypatch, path, body, method, legacy_limit, override
):
    adapter = _RoutingAdapter("served")
    serving_method = AsyncMock(wraps=getattr(adapter, method))
    monkeypatch.setattr(adapter, method, serving_method)
    _install_models(monkeypatch, {settings.default_reasoning_model: adapter})

    # The very same model keeps the historical endpoint limit until the task is selected.
    response = client.post(path, json={**body, "model": settings.default_reasoning_model})
    assert response.status_code == 200, response.text
    assert serving_method.await_args.args[1].max_tokens == legacy_limit

    reasoning = {**body, "task": "reasoning"}
    response = client.post(path, json=reasoning)
    assert response.status_code == 200, response.text
    assert serving_method.await_args.args[1].max_tokens == 2048

    monkeypatch.setattr(settings, "default_reasoning_max_tokens", 777)
    for fields, expected in [({}, 777), (override, 19)]:
        response = client.post(path, json={**reasoning, **fields})
        assert response.status_code == 200, response.text
        assert serving_method.await_args.args[1].max_tokens == expected
