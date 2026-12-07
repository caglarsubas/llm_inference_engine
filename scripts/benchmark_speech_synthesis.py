"""Synthesize two fixed prompts, then verify their words with an independent ASR model."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

PROMPTS = (
    "The blue train arrives at the station on Friday morning.",
    "Send the revised report to the finance team after lunch.",
)
MODELS = {
    "qwen": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "0c0e3051f131929182e2c023b9537f8b1c68adfe"),
    "kokoro": ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987"),
}
ASR = ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120")
WEIGHT_DIGESTS = {
    MODELS["qwen"][0]: {
        "model.safetensors": "38b1d5971bdbd982b561cccec982669a53b0537c3cf5e9bd4778ed07bb2f5137",
        "speech_tokenizer/model.safetensors": "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
    },
    MODELS["kokoro"][0]: {
        "kokoro-v1_0.pth": "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
        "voices/af_heart.pt": "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff",
    },
    ASR[0]: {"model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"},
}


def pinned_model(repo_id, revision, model_dir, patterns=None):
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = Path(
            snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=patterns)
        )
    for filename, expected in WEIGHT_DIGESTS[repo_id].items():
        with (model_dir / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Weight digest mismatch for {repo_id} at {filename}")
    return model_dir


def synthesize(args):
    import numpy as np
    import soundfile as sf
    import torch

    repo_id, revision = MODELS[args.model]
    kokoro_files = ["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"]
    path = pinned_model(
        repo_id, revision, args.model_dir, kokoro_files if args.model == "kokoro" else None
    )
    torch.manual_seed(42)
    packages = {"torch": version("torch")}
    start = perf_counter()
    if args.model == "qwen":
        from qwen_tts import Qwen3TTSModel

        dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
        model = Qwen3TTSModel.from_pretrained(
            str(path), device_map=args.device, dtype=dtype, attn_implementation="sdpa"
        )
        voice = "Ryan"
        packages["qwen-tts"] = version("qwen-tts")
        decoding = {"do_sample": False, "subtalker_dosample": False} if args.greedy else {}

        def speak(prompt):
            waves, sr = model.generate_custom_voice(
                text=prompt,
                language="English",
                speaker=voice,
                max_new_tokens=192,
                **decoding,
            )
            return np.asarray(waves[0]), sr

    else:
        from kokoro import KModel, KPipeline

        model = (
            KModel(
                repo_id=repo_id,
                config=str(path / "config.json"),
                model=str(path / "kokoro-v1_0.pth"),
            )
            .to(args.device)
            .eval()
        )
        pipeline = KPipeline(lang_code="a", repo_id=repo_id, model=model)
        voice = "af_heart"
        voice_pack = torch.load(
            path / "voices" / f"{voice}.pt", map_location="cpu", weights_only=True
        )
        packages.update(kokoro=version("kokoro"), misaki=version("misaki"))

        def speak(prompt):
            chunks = [result.audio.cpu().numpy() for result in pipeline(prompt, voice=voice_pack)]
            return np.concatenate(chunks), 24_000

    load_seconds = perf_counter() - start
    cases = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(PROMPTS, 1):
        start = perf_counter()
        with torch.inference_mode():
            audio, sample_rate = speak(prompt)
        seconds = perf_counter() - start
        if audio.ndim != 1 or not np.isfinite(audio).all() or audio.size == 0:
            raise ValueError("Expected a finite mono waveform")
        wav = args.output_dir / f"{args.model}-{i}.wav"
        sf.write(wav, audio, sample_rate, subtype="PCM_16")
        duration = len(audio) / sample_rate
        rms = float(np.sqrt(np.mean(audio.astype("float64") ** 2)))
        cases.append(
            {
                "prompt": prompt,
                "file": wav.name,
                "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                "sample_rate_hz": sample_rate,
                "seconds": round(duration, 3),
                "rms": round(rms, 5),
                "generation_seconds": round(seconds, 3),
                "real_time_factor": round(seconds / duration, 3),
                "signal_pass": bool(1 <= duration <= 15 and rms > 0.005),
            }
        )
    receipt = {
        "model": repo_id,
        "revision": revision,
        "voice": voice,
        "device": args.device,
        "packages": packages,
        "load_seconds": round(load_seconds, 3),
        "cases": cases,
    }
    if args.model == "qwen":
        receipt.update(
            dtype=str(dtype),
            decoding="greedy" if args.greedy else "publisher-sampling",
            seed=42,
            max_new_tokens=192,
        )
    return receipt


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def word_errors(reference, hypothesis):
    # Levenshtein edit count on words.
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(hypothesis, 1):
            next_row.append(min(row[j] + 1, next_row[j - 1] + 1, row[j - 1] + (actual != expected)))
        row = next_row
    return row[-1]


def verify(args, receipt):
    import numpy as np
    from faster_whisper import WhisperModel
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    path = pinned_model(*ASR, args.model_dir)
    asr = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=4)
    total_errors = total_words = 0
    for case in receipt["cases"]:
        wav = args.output_dir / case["file"]
        if hashlib.sha256(wav.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Waveform digest mismatch for {wav}")
        rate, pcm = wavfile.read(wav)
        if pcm.ndim != 1 or pcm.dtype != np.int16 or rate != case["sample_rate_hz"]:
            raise ValueError(f"Expected mono PCM16 at the reported synthesis rate in {wav}")
        case.update(
            wav_rate_hz=int(rate), wav_channels=1, wav_encoding="PCM16", wav_frames=pcm.size
        )
        audio = resample_poly(pcm.astype(np.float32) / 32768, 16000, rate)
        segments, _ = asr.transcribe(
            audio, language="en", beam_size=5, temperature=0.0, condition_on_previous_text=False
        )
        text = " ".join(s.text.strip() for s in segments)
        reference = words(case["prompt"])
        errors = word_errors(reference, words(text))
        case.update(asr_transcript=text, word_errors=errors, reference_words=len(reference))
        total_errors += errors
        total_words += len(reference)
    receipt["asr"] = {
        "model": ASR[0],
        "revision": ASR[1],
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 5,
        "faster_whisper": version("faster-whisper"),
        "ctranslate2": version("ctranslate2"),
        "scipy": version("scipy"),
        "word_errors": total_errors,
        "reference_words": total_words,
        "wer": total_errors / total_words,
    }
    receipt["passed"] = (
        all(case["signal_pass"] for case in receipt["cases"]) and total_errors / total_words <= 0.10
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["synthesize", "verify"])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "--model-dir", type=Path, help="Local pinned TTS or verification ASR snapshot"
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument(
        "--greedy", action="store_true", help="Disable sampling in both Qwen decoders"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.greedy and (args.action != "synthesize" or args.model != "qwen"):
        parser.error("--greedy applies only to Qwen synthesis")
    receipt = args.output_dir / f"{args.model}.json"
    if args.action == "synthesize":
        result = synthesize(args)
    else:
        result = verify(args, json.loads(receipt.read_text()))
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(receipt)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
