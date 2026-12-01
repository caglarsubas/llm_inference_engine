"""Optional authenticated, offline faster-whisper transcription service."""

from __future__ import annotations

import asyncio
import os
import wave
from bisect import bisect_right
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .auth import load_keys, require_identity
from .config import settings

MODEL_ID = "Systran/faster-whisper-small"
MODEL_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
DIARIZATION_ID = "pyannote/speaker-diarization-community-1"
DIARIZATION_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
SAMPLE_RATE = 16_000
MAX_SECONDS = 600
MAX_REQUEST_BYTES = SAMPLE_RATE * 2 * MAX_SECONDS + 64 * 1024


def read_pcm(file):
    """Accept one uncompressed, bounded PCM stream shared by both models."""
    try:
        with wave.open(file, "rb") as recording:
            if (recording.getnchannels(), recording.getsampwidth(), recording.getframerate()) != (
                1,
                2,
                SAMPLE_RATE,
            ):
                raise HTTPException(422, "expected mono 16 kHz signed 16-bit PCM WAV")
            frames = recording.getnframes()
            if frames > SAMPLE_RATE * MAX_SECONDS:
                raise HTTPException(413, "recording exceeds ten minutes")
            pcm = recording.readframes(frames)
            if frames == 0 or len(pcm) != frames * 2:
                raise HTTPException(422, "empty or truncated WAV")
            return pcm
    except (EOFError, wave.Error, OSError) as exc:
        raise HTTPException(422, "invalid PCM WAV") from exc


def label_words(segments, turns):
    """Assign a word to the exclusive speaker turn with the longest overlap."""
    ends = [end for _, end, _ in turns]
    for segment in segments:
        for word in segment["words"]:
            start, end = word["start"], word["end"]
            best_overlap = 0.0
            word["speaker"] = None
            index = bisect_right(ends, start)
            while index < len(turns) and turns[index][0] < end:
                turn_start, turn_end, speaker = turns[index]
                overlap = min(end, turn_end) - max(start, turn_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    word["speaker"] = speaker
                index += 1


class SpeechWorker:
    def __init__(self, whisper, diarizer=None):
        self.whisper = whisper
        self.diarizer = diarizer

    def transcribe(self, file, language, diarize):
        import numpy as np

        waveform = np.frombuffer(read_pcm(file), dtype="<i2").astype(np.float32) / 32768
        if language is not None and language not in self.whisper.supported_languages:
            raise HTTPException(422, "unsupported language code")
        if diarize and self.diarizer is None:
            raise HTTPException(503, "speaker diarization is not configured")
        iterator, info = self.whisper.transcribe(
            waveform, language=language, word_timestamps=True, beam_size=5
        )
        segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "words": [
                    {"start": word.start, "end": word.end, "word": word.word}
                    for word in seg.words or []
                ],
            }
            for seg in iterator
        ]
        result = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "language": info.language,
            "duration": len(waveform) / SAMPLE_RATE,
            "text": "".join(seg["text"] for seg in segments).strip(),
            "segments": segments,
        }
        if diarize:
            import torch

            annotation = self.diarizer(
                {"waveform": torch.from_numpy(waveform).unsqueeze(0), "sample_rate": SAMPLE_RATE}
            ).exclusive_speaker_diarization
            turns = [
                (turn.start, turn.end, str(speaker))
                for turn, _, speaker in annotation.itertracks(yield_label=True)
            ]
            label_words(segments, turns)
            result["diarization_model"] = DIARIZATION_ID
            result["diarization_revision"] = DIARIZATION_REVISION
            result["speaker_turns"] = [
                {"start": start, "end": end, "speaker": speaker} for start, end, speaker in turns
            ]
        return result


def load_worker():
    # These flags must precede imports of pyannote and huggingface_hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    from faster_whisper import WhisperModel

    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
    if not all(
        (path / name).is_file()
        for name in ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt")
    ):
        raise ValueError("the local cache must contain the complete pinned CTranslate2 snapshot")
    whisper = WhisperModel(str(path), device="cpu", compute_type="int8", local_files_only=True)
    diarizer = None
    diarization_setting = os.environ.get("SPEECH_DIARIZATION", "false").lower()
    if diarization_setting not in {"true", "false"}:
        raise ValueError("SPEECH_DIARIZATION must be true or false")
    if diarization_setting == "true":
        diarizer_dir = snapshot_download(
            DIARIZATION_ID, revision=DIARIZATION_REVISION, local_files_only=True
        )
        if not (Path(diarizer_dir) / "config.yaml").is_file():
            raise ValueError("the local cache must contain the pinned Community-1 snapshot")
        from pyannote.audio import Pipeline

        diarizer = Pipeline.from_pretrained(Path(diarizer_dir))
        if diarizer is None:
            raise ValueError("unable to load local speaker diarization pipeline")
    return SpeechWorker(whisper, diarizer)


@asynccontextmanager
async def lifespan(app):
    if not settings.auth_enabled:
        raise RuntimeError("the speech worker requires AUTH_ENABLED=true")
    # An optional routing policy also activates when only its last-known-good
    # envelope is present. Do not load or update the gateway's policy files here.
    if (
        settings.model_routing_policy_required
        or settings.model_routing_policy_file.exists()
        or settings.model_routing_last_known_good_file.exists()
        or settings.model_plane_workload_surface != "unrestricted"
        or settings.model_plane_runtime_control_enabled
    ):
        raise RuntimeError(
            "the standalone speech worker cannot enforce signed routing, certified workload "
            "surfaces or runtime control; use an unrestricted standalone deployment"
        )
    load_keys()
    app.state.worker = load_worker()
    app.state.busy = asyncio.Lock()
    yield


app = FastAPI(title="Local speech transcription", lifespan=lifespan)


class UploadTooLarge(MultiPartException):
    pass


@app.post("/v1/audio/transcriptions", dependencies=[Depends(require_identity)])
async def transcribe(request: Request):
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise HTTPException(415, "expected multipart/form-data")
    if request.app.state.busy.locked():
        raise HTTPException(429, "transcription worker busy", headers={"Retry-After": "2"})
    async with request.app.state.busy:

        async def bounded_upload():
            size = 0
            deadline = asyncio.get_running_loop().time() + 60
            stream = request.stream()
            while True:
                try:
                    async with asyncio.timeout_at(deadline):
                        chunk = await anext(stream)
                except StopAsyncIteration:
                    return
                except (TimeoutError, ClientDisconnect) as exc:
                    raise MultiPartException("audio upload interrupted or timed out") from exc
                size += len(chunk)
                if size > MAX_REQUEST_BYTES:
                    raise UploadTooLarge("audio upload exceeds size limit")
                yield chunk

        parser = MultiPartParser(
            request.headers, bounded_upload(), max_files=1, max_fields=4, max_part_size=1024
        )
        try:
            form = await parser.parse()
        except UploadTooLarge as exc:
            raise HTTPException(413, exc.message) from exc
        except MultiPartException as exc:
            raise HTTPException(400, exc.message) from exc
        try:
            if set(form) - {"file", "model", "language", "diarize", "response_format"}:
                raise HTTPException(422, "unexpected multipart field")
            if len(form.multi_items()) != len(form):
                raise HTTPException(422, "duplicate multipart field")
            if form.get("model") != MODEL_ID:
                raise HTTPException(422, f"expected model {MODEL_ID}")
            file = form.get("file")
            if not isinstance(file, UploadFile):
                raise HTTPException(422, "expected WAV upload in the file field")
            language = form.get("language")
            diarize = form.get("diarize", "false")
            response_format = form.get("response_format", "json")
            if diarize not in ("true", "false") or response_format not in ("json", "verbose_json"):
                raise HTTPException(422, "invalid diarize or response_format option")
            if diarize == "true" and response_format != "verbose_json":
                raise HTTPException(422, "diarization requires response_format=verbose_json")
            result = await run_in_threadpool(
                request.app.state.worker.transcribe, file.file, language, diarize == "true"
            )
            return result if response_format == "verbose_json" else {"text": result["text"]}
        finally:
            await form.close()
