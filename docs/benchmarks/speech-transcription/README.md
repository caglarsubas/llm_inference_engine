# Local transcription qualification

On 1 December 2026 a loopback worker transcribed three fixed synthetic recordings over authenticated HTTP. The worker used the [Systran small CTranslate2 checkpoint](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120), faster-whisper 1.2.1, CTranslate2 4.9.1, CPU INT8 compute and beam size 5 on an Apple M5 Max running macOS 27.2.1. The stored model.bin SHA-256 is `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`. Model loading took place at startup, before timing. Each row is a single request with a supplied language and word timestamps.

| Case | Audio | Word errors / words | WER | HTTP time | Real-time factor | Mean phrase boundary error |
|---|---:|---:|---:|---:|---:|---:|
| Short English | 3.50 s | 0 / 8 | 0% | 1.36 s | 0.390 | 0.360 s |
| Short Turkish | 6.93 s | 0 / 9 | 0% | 1.41 s | 0.204 | 0.365 s |
| Alternating English voices | 143.87 s | 1 / 431 | 0.23% | 21.68 s | 0.151 | 0.158 s |

The fixtures contain clean macOS-generated speech. English uses the Samantha and Daniel voices and Turkish uses Yelda. FLAC stores the exact mono 16 kHz PCM used in qualification. The references record each phrase, voice, clip boundary and file hash. Phrase boundaries use the amplitude-trimmed synthesis clips. The scorer compares the first and last matched ASR word timestamp with the corresponding reference boundary. All 80 phrase boundaries matched. WER uses case-folded words after punctuation removal and accounts for Turkish dotted/dotless I. Real-time factor is HTTP duration divided by audio duration. Performance on spontaneous, noisy or overlapping speech remains unmeasured. [Reference transcripts](references.json) · [Complete responses and timings](results.json)

**Speaker diarization remains unqualified.** The authenticated download of the [Community-1 configuration](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee) returned HTTP 403 for this account. A request requiring speakers returned HTTP 503 with the ASR-only worker. No model-derived speaker assignments or diarization error rate were recorded. The second English voice in the fixture provides labeled turns for an authorized evaluation.

## Run the worker

The worker is a separate service on loopback. It requires Python 3.11+, the normal tenant key file format and a separate operator-provisioned key file for this worker. Startup refuses a required signed routing policy, a mounted candidate or last-known-good policy file, a certified workload surface, or enabled model-plane runtime control. Those deployments require integration with the gateway’s policy enforcement before serving speech. The main inference gateway has its own concurrency and billing policies. This worker allows one audio request at a time and returns 429 when busy. Start one process to enforce this limit.

From the repository root, create the isolated environment and fetch the pinned public weights once.

```sh
uv venv --python 3.12 /tmp/local-speech-venv
uv pip install --python /tmp/local-speech-venv/bin/python -r docs/benchmarks/speech-transcription/requirements.txt
/tmp/local-speech-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Systran/faster-whisper-small", revision="536b0662742c02347bc0e980a01041f333bce120", allow_patterns=["config.json","model.bin","tokenizer.json","vocabulary.txt"])'
AUTH_ENABLED=true AUTH_KEYS_FILE=/absolute/path/to/worker-keys.json PYTHONPATH=src \
  /tmp/local-speech-venv/bin/uvicorn inference_engine.speech_worker:app --host 127.0.0.1 --port 8094
```

The worker loads its pinned snapshots from the local Hugging Face cache, disables model downloads and pyannote telemetry during serving, and requires bearer authentication. Post a mono, 16 kHz, 16-bit PCM WAV of up to ten minutes as multipart form data. A 60-second upload deadline and a total multipart size limit apply. Use FFmpeg to convert other input formats.

```sh
ffmpeg -i input.flac -ar 16000 -ac 1 -c:a pcm_s16le input.wav
curl --fail-with-body -H "Authorization: Bearer ${SPEECH_BENCH_TOKEN}" \
  -F language=en \
  -F response_format=verbose_json -F file=@input.wav \
  http://127.0.0.1:8094/v1/audio/transcriptions
```

Omitting the multipart `model` field selects `DEFAULT_TRANSCRIPTION_MODEL`, which defaults to `Systran/faster-whisper-small`. Add `-F model=Systran/faster-whisper-small` to choose it explicitly. To enable more checkpoints, set `SPEECH_MODEL_REVISIONS` to a JSON object mapping each enabled CTranslate2 Hub repository ID to its 40-character commit SHA, including the configured default. Provision the pinned snapshots in the local cache before serving. Both settings can be supplied in the environment or the worker's `.env` file.

The default loads on startup. An explicit override loads the selected revision on demand under the same single-request lock and releases the previous recognizer. The next request that omits the model returns to the configured default. An unknown ID returns 422, and a configured override whose pinned snapshot cannot load returns 503.

The default JSON response contains the transcript. Verbose JSON also includes the model revision, language, duration, segment and word times in seconds. Omitting `language` enables model language detection. To reproduce the three requests, set `SPEECH_BENCH_TOKEN` to a provisioned worker key and run:

```sh
/tmp/local-speech-venv/bin/python scripts/benchmark_speech_transcription.py \
  --base-url http://127.0.0.1:8094 --output /tmp/speech-results.json
```

For operator-authorized Community-1 use, fetch the gated snapshot under an approved Hugging Face account and install the optional pyannote dependency in the speech environment. Restart the worker with `SPEECH_DIARIZATION=true`. It loads the pinned local directory on startup and fails startup if the cache is incomplete.

```sh
uv pip install --python /tmp/local-speech-venv/bin/python 'pyannote.audio==4.0.4'
/tmp/local-speech-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("pyannote/speaker-diarization-community-1", revision="3533c8cf8e369892e6b79ff1bf80f7b0286a54ee")'
```

Send `diarize=true` and `response_format=verbose_json` to obtain exclusive speaker turns plus word-level speaker assignments. Each word takes the speaker with the greatest temporal overlap, or null when no turn overlaps it. Add `--diarize` to the benchmark command to score the optimal speaker mapping over the reference turns, including missed speech, false alarms and speaker confusion with zero collar. [Community-1 model and license](https://huggingface.co/pyannote/speaker-diarization-community-1) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
