# Speech synthesis with preset voices

This local workload compares Qwen3-TTS 1.7B CustomVoice with the portfolio’s Kokoro-82M baseline. Both synthesize the same two short English utterances with a preset voice. The test measures generation time, audio duration and transcription accuracy in the native runtimes.

## December 1, 2026 results

On an Apple M5 Max running macOS 27.2.1, **Qwen3-TTS on CPU/FP32 and Kokoro on CPU each reproduced all 20 reference words**. Kokoro generated 7.55 seconds of speech in 0.61 seconds. Qwen generated 6.32 seconds in 9.08 seconds on CPU. Both MPS/BF16 attempts failed the intelligibility criterion. All eight files had the expected mono PCM16 format and 24 kHz sample rate, and passed the signal checks.

| Configuration | Word errors / 20 | Generation time | Audio duration | Real-time factor | Result |
|---|---:|---:|---:|---:|---|
| Kokoro CPU, af_heart | 0 | 0.61 s | 7.55 s | 0.08 | [Pass](kokoro-cpu/kokoro.json) |
| Qwen MPS/BF16, Ryan, greedy | 12 | 26.67 s | 7.20 s | 3.70 | [Fail](qwen-mps-greedy/qwen.json) |
| Qwen MPS/BF16, Ryan, publisher sampling | 20 | 44.09 s | 16.72 s | 2.64 | [Fail](qwen-mps/qwen.json) |
| Qwen CPU/FP32, Ryan, publisher sampling | 0 | 9.08 s | 6.32 s | 1.44 | [Pass](qwen-cpu/qwen.json) |

The first Qwen run disabled sampling in both decoders. The second used the pinned publisher sampling configuration. The CPU control retained those sampling settings, the seed, the token limit and both prompts. The results distinguish the tested device and precision combinations. With only two utterances per configuration, the measured times are examples of these specific calls. [Kokoro sample](kokoro-cpu/kokoro-2.wav) · [Qwen CPU sample](qwen-cpu/qwen-2.wav) · [Qwen MPS sample](qwen-mps/qwen-2.wav)

## Criteria

Each utterance must produce finite mono audio lasting 1–15 seconds with RMS amplitude above 0.005. A pinned faster-whisper-small recognizer transcribes each generated WAV using English, CPU INT8 and beam size five. The combined word error rate must be at most 10%. Scoring ignores capitalization and punctuation and counts insertions, deletions and substitutions. Real-time factor divides generation time by audio duration and excludes weight downloads and model loading. The first generation includes runtime warm-up.

The verifier checks the recorded header and waveform digest, then resamples PCM to 16 kHz. It compares lowercase English alphanumeric tokens. Non-English output can therefore count as missing English words without counting every additional foreign token. For example, the second MPS sampling result contains a repeated Chinese character in the raw transcript. Each receipt preserves the raw transcript. This smoke test measures intelligibility as perceived by one recognizer. Human listening preference, multilingual pronunciation and streaming latency require separate evaluations.

## Reproduce

Use an isolated Python 3.12 environment. The script retrieves each model at the revision recorded in its receipt. For an existing verified download, pass its snapshot directory with `--model-dir`. For `verify`, this directory identifies the ASR model.

```bash
uv venv --python 3.12 /tmp/tts-benchmark
uv pip install --python /tmp/tts-benchmark/bin/python \
  'torch==2.8.0' 'torchaudio==2.8.0' 'qwen-tts==0.1.1' 'kokoro==0.9.4' soundfile \
  'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
uv pip install --python /tmp/tts-benchmark/bin/python 'faster-whisper==1.2.1' 'ctranslate2==4.9.1' scipy
export PYTORCH_ENABLE_MPS_FALLBACK=1
out=/tmp/speech-synthesis-results
/tmp/tts-benchmark/bin/python scripts/benchmark_speech_synthesis.py synthesize qwen --device cpu --output-dir "$out"
/tmp/tts-benchmark/bin/python scripts/benchmark_speech_synthesis.py synthesize kokoro --device cpu --output-dir "$out"
/tmp/tts-benchmark/bin/python scripts/benchmark_speech_synthesis.py verify qwen --output-dir "$out"
/tmp/tts-benchmark/bin/python scripts/benchmark_speech_synthesis.py verify kokoro --output-dir "$out"
```

The script writes a WAV per utterance and one JSON receipt per model. To reproduce a Qwen Metal run, pass `--device mps` with a fresh output directory, then run verification against that directory. Add `--greedy` to the synthesis command for the greedy control. Verification writes the receipt before returning a failing status for a missed criterion. [Qwen runtime](https://github.com/QwenLM/Qwen3-TTS) · [Kokoro runtime](https://github.com/hexgrad/kokoro) · [ASR model revision](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)
