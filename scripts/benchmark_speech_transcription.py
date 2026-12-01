"""Evaluate the local speech worker with the versioned synthetic speech fixtures."""

import argparse
import difflib
import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

FIXTURES = Path(__file__).resolve().parents[1] / "docs/benchmarks/speech-transcription"


def words(text, language):
    # Turkish case folding must distinguish dotted and dotless I.
    if language == "tr":
        text = text.translate(str.maketrans({"I": "ı", "İ": "i"}))
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        updated = [i]
        for j, actual in enumerate(hypothesis, 1):
            updated.append(min(row[j] + 1, updated[-1] + 1, row[j - 1] + (actual != expected)))
        row = updated
    return row[-1]


def score(case, result):
    language = case["language"]
    reference = []
    boundaries = []
    for phrase in case["phrases"]:
        boundaries.append((len(reference), "start", phrase["start"]))
        reference.extend(words(phrase["text"], language))
        boundaries.append((len(reference) - 1, "end", phrase["end"]))
    observed = []
    for seg in result["segments"]:
        for word in seg["words"]:
            for token in words(word["word"], language):
                observed.append((token, word))
    hypothesis = [token for token, _ in observed]
    mapping = {}
    for block in difflib.SequenceMatcher(
        None, reference, hypothesis, autojunk=False
    ).get_matching_blocks():
        for i in range(block.size):
            mapping[block.a + i] = block.b + i
    errors = [
        abs(observed[mapping[i]][1][edge] - target)
        for i, edge, target in boundaries
        if i in mapping
    ]
    edits = edit_distance(reference, words(result["text"], language))
    return {
        "reference_words": len(reference),
        "word_errors": edits,
        "wer": edits / len(reference),
        "matched_phrase_edges": len(errors),
        "total_phrase_edges": len(boundaries),
        "mean_abs_phrase_edge_error_s": statistics.mean(errors) if errors else None,
    }


def diarization_score(case, turns):
    """Zero-collar DER for the exclusive, non-overlapping fixture turns."""
    from scipy.optimize import linear_sum_assignment

    refs = [(p["start"], p["end"], p["voice"]) for p in case["phrases"]]
    hyps = [(p["start"], p["end"], p["speaker"]) for p in turns]
    voices = sorted({label for _, _, label in refs})
    speakers = sorted({label for _, _, label in hyps})
    overlap = [[0.0] * len(speakers) for _ in voices]
    for r0, r1, voice in refs:
        for h0, h1, speaker in hyps:
            overlap[voices.index(voice)][speakers.index(speaker)] += max(
                0, min(r1, h1) - max(r0, h0)
            )
    ref_duration = sum(end - start for start, end, _ in refs)
    hyp_duration = sum(end - start for start, end, _ in hyps)
    shared = sum(sum(row) for row in overlap)
    matched = 0.0
    if speakers:
        rows, cols = linear_sum_assignment(overlap, maximize=True)
        matched = sum(overlap[i][j] for i, j in zip(rows, cols))
    missed = max(0.0, ref_duration - shared)
    false_alarm = max(0.0, hyp_duration - shared)
    confused = max(0.0, shared - matched)
    return {
        "missed_seconds": missed,
        "false_alarm_seconds": false_alarm,
        "confusion_seconds": confused,
        "reference_speech_seconds": ref_duration,
        "der": (missed + false_alarm + confused) / ref_duration,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8094")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--diarize", action="store_true", help="also score exclusive speaker turns (requires scipy)"
    )
    args = parser.parse_args()
    refs = json.loads((FIXTURES / "references.json").read_text())
    rows = []
    headers = {"Authorization": "Bearer " + os.environ["SPEECH_BENCH_TOKEN"]}
    with httpx.Client(base_url=args.base_url, headers=headers, timeout=600) as client:
        for case_id, case in refs.items():
            fixture = FIXTURES / case["file"]
            if hashlib.sha256(fixture.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"fixture digest mismatch for {case_id}")
            # A seekable WAV has a finite data chunk length in its header.
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "fixture.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-i", str(fixture), str(wav)], check=True)
                with wav.open("rb") as audio:
                    start = time.monotonic()
                    response = client.post(
                        "/v1/audio/transcriptions",
                        files={"file": ("fixture.wav", audio, "audio/wav")},
                        data={
                            "model": "Systran/faster-whisper-small",
                            "response_format": "verbose_json",
                            "diarize": "true" if args.diarize else "false",
                            "language": case["language"],
                        },
                    )
                    elapsed = time.monotonic() - start
            response.raise_for_status()
            result = response.json()
            rows.append(
                {
                    "case": case_id,
                    "audio_seconds": result["duration"],
                    "elapsed_seconds": elapsed,
                    "real_time_factor": elapsed / result["duration"],
                    **score(case, result),
                    **(
                        {"diarization": diarization_score(case, result["speaker_turns"])}
                        if args.diarize
                        else {}
                    ),
                    "response": result,
                }
            )
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
