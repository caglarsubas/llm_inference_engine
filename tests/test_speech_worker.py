import io
import sys
import wave
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from inference_engine import speech_worker as speech


def sample(frames=160, rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as handle:
        handle.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        handle.writeframes(b"\0\0" * frames)
    return data.getvalue()


@pytest.mark.parametrize("data", [b"RIFF", sample(0), sample(rate=44100), sample()[:-2]])
def test_invalid_wav(data):
    with pytest.raises(HTTPException) as err:
        speech.read_pcm(io.BytesIO(data))
    assert err.value.status_code == 422


def test_decoded_length_bound(monkeypatch):
    monkeypatch.setattr(speech, "MAX_SECONDS", 0.1)
    with pytest.raises(HTTPException) as err:
        speech.read_pcm(io.BytesIO(sample(1601)))
    assert err.value.status_code == 413


def test_diarization_aligns_words_inside_a_segment_and_preserves_silence():
    words = [
        {"start": 0.2, "end": 0.5},
        {"start": 0.9, "end": 1.5},
        {"start": 2.2, "end": 2.6},
    ]
    speech.label_words([{"words": words}], [(0, 1, "A"), (1, 2, "B")])
    assert [word["speaker"] for word in words] == ["A", "B", None]


def test_word_labels_from_local_diarizer(monkeypatch):
    class Recognizer:
        supported_languages = ["en"]

        def transcribe(self, waveform, **options):
            assert options == {"language": "en", "word_timestamps": True, "beam_size": 5}
            word = SimpleNamespace(start=0, end=0.01, word=" hi")
            segment = SimpleNamespace(start=0, end=0.01, text=" hi", words=[word])
            return [segment], SimpleNamespace(language="en")

    def diarizer(audio):
        assert audio["waveform"].shape == (1, 160)
        assert audio["sample_rate"] == 16000
        turn = SimpleNamespace(start=0, end=0.01)
        annotation = SimpleNamespace(itertracks=lambda yield_label: [(turn, None, "SPEAKER_00")])
        return SimpleNamespace(exclusive_speaker_diarization=annotation)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            from_numpy=lambda array: SimpleNamespace(unsqueeze=lambda axis: array[None, :])
        ),
    )
    worker = speech.SpeechWorker(Recognizer(), diarizer=diarizer)
    result = worker.transcribe(io.BytesIO(sample()), "en", True)
    assert result["text"] == "hi"
    assert result["speaker_turns"] == [{"speaker": "SPEAKER_00", "start": 0, "end": 0.01}]
    assert result["segments"][0]["words"][0]["speaker"] == "SPEAKER_00"
    worker.diarizer = None
    with pytest.raises(HTTPException) as exc:
        worker.transcribe(io.BytesIO(sample()), "en", True)
    assert exc.value.status_code == 503


def test_worker_rejects_disabled_auth(monkeypatch):
    monkeypatch.setattr(speech.settings, "auth_enabled", False)
    with pytest.raises(RuntimeError, match="AUTH_ENABLED"):
        with TestClient(speech.app):
            pass


@pytest.mark.parametrize(
    "control", ["required", "candidate", "last_known_good", "surface", "runtime"]
)
def test_startup_refuses_governed_configuration(monkeypatch, tmp_path, control):
    candidate = tmp_path / "policy.json"
    lkg = tmp_path / "policy.lkg.json"
    monkeypatch.setattr(speech.settings, "auth_enabled", True)
    monkeypatch.setattr(speech.settings, "model_routing_policy_file", candidate)
    monkeypatch.setattr(speech.settings, "model_routing_last_known_good_file", lkg)
    monkeypatch.setattr(speech.settings, "model_routing_policy_required", control == "required")
    monkeypatch.setattr(
        speech.settings, "model_plane_runtime_control_enabled", control == "runtime"
    )
    monkeypatch.setattr(
        speech.settings,
        "model_plane_workload_surface",
        "onion-model-plane-workload-v1" if control == "surface" else "unrestricted",
    )
    if control == "candidate":
        candidate.write_text("candidate")
    if control == "last_known_good":
        lkg.write_text("last known good")
    monkeypatch.setattr(speech, "load_worker", lambda: pytest.fail("unexpected model load"))
    with pytest.raises(RuntimeError, match="cannot enforce signed routing"):
        with TestClient(speech.app):
            pass


def test_transcription_upload(monkeypatch, tmp_path):
    pytest.importorskip("python_multipart")
    from inference_engine import auth

    monkeypatch.setattr(speech.settings, "auth_enabled", True)
    monkeypatch.setattr(speech.settings, "model_routing_policy_required", False)
    monkeypatch.setattr(speech.settings, "model_plane_runtime_control_enabled", False)
    monkeypatch.setattr(speech.settings, "model_plane_workload_surface", "unrestricted")
    monkeypatch.setattr(speech.settings, "model_routing_policy_file", tmp_path / "policy.json")
    monkeypatch.setattr(
        speech.settings, "model_routing_last_known_good_file", tmp_path / "lkg.json"
    )
    keys = tmp_path / "auth.json"
    keys.write_text('[{"key":"fixture-token","tenant":"fixture"}]')
    monkeypatch.setattr(speech.settings, "auth_keys_file", keys)
    # Startup loads the shared module's key index. Preserve it for unrelated tests.
    for name in ("_keys_by_value", "_keys_digest", "_keys_loaded"):
        monkeypatch.setattr(auth, name, getattr(auth, name))

    class Worker:
        def transcribe(self, file, language, diarize):
            assert speech.read_pcm(file) == b"\0\0" * 160
            assert language == "en"
            assert diarize is False
            return {"text": "local transcription", "segments": []}

    monkeypatch.setattr(speech, "load_worker", Worker)
    with TestClient(speech.app) as client:
        url = "/v1/audio/transcriptions"
        files = {"file": ("fixture.wav", sample(), "audio/wav")}
        data = {"model": speech.MODEL_ID, "language": "en"}
        assert client.post(url, data=data, files=files).status_code == 401
        client.headers["authorization"] = "Bearer fixture-token"
        assert client.post(url, data=data, files=files).json() == {"text": "local transcription"}
        assert client.post(url, data={**data, "diarize": "true"}, files=files).status_code == 422
        verbose = client.post(url, data={**data, "response_format": "verbose_json"}, files=files)
        assert verbose.status_code == 200
        assert verbose.json()["segments"] == []
        assert client.post(url, json={}).status_code == 415
        monkeypatch.setattr(speech, "MAX_REQUEST_BYTES", 100)
        assert client.post(url, data=data, files=files).status_code == 413
