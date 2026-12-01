"""Qualify pinned retrieval checkpoints on labeled text, image and sound queries."""

import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer

if __package__:
    from .qualify_local_model_routes import PASSAGES, QUERIES, catalog, embedding_check, local_url
else:
    from qualify_local_model_routes import PASSAGES, QUERIES, catalog, embedding_check, local_url

MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "docs/benchmarks/portfolio-retrieval/checkpoint-files.json"
)
CHECKPOINTS = json.loads(MANIFEST.read_bytes())
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Published positive and lexical distractor pairs in docs/MODEL_PORTFOLIO_RESEARCH.md.
HARD_CASES = [
    (
        "How do I keep a cut avocado from turning brown?",
        "Brush the exposed flesh with lemon juice and refrigerate it in an airtight container.",
        "The avocado tree turns brown in winter when its leaves dry out.",
    ),
    (
        "How can I stop a door hinge from squeaking?",
        "Apply a few drops of lubricant to the hinge pin and swing the door back and forth.",
        "The door hinge showroom displays antique hinges and decorative door handles.",
    ),
    (
        "What causes the ocean tides to rise and fall?",
        "The gravitational attraction of the Moon and, to a lesser extent, the Sun creates the periodic change in sea level.",
        "The ocean tides calendar lists the rise and fall times for every harbor.",
    ),
]
PHOTOS = {
    "astronaut": "an astronaut wearing a spacesuit",
    "chelsea": "a close-up photo of a cat",
    "coffee": "a cup of coffee on a saucer",
    "rocket": "a space rocket on a launch pad",
    "camera": "a person using a camera on a tripod",
}
# ESC-10 fold 1 clips from ESC-50 revision 33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.
SOUNDS = {
    "1-100032-A-0.wav": (
        "a dog barking",
        "f40a849a2375c8c63312a73dd2dd6c74007301fcc21b4be2ece29a642831e3d8",
    ),
    "1-172649-A-40.wav": (
        "a helicopter flying",
        "23ad50d792907e1caa894e6e31bb623938ae0417606b830b433da11ca2ecb2f4",
    ),
    "1-26143-A-21.wav": (
        "a person sneezing",
        "8e32762c8c48e5414dbecc2979833748cb838ba476bac75d2a512262ef842eb0",
    ),
    "1-28135-A-11.wav": (
        "waves breaking on the shore",
        "4d04b84d490c4d9ab28a52c4c96d1b14c2f8b132fc4be38166197ae814920742",
    ),
    "1-26806-A-1.wav": (
        "a rooster crowing",
        "9021db2a8218814e1f90957a179589c7f3167fd1f235f58019890064e23ee5be",
    ),
}


def load_model(model, weights_dir, processor_cls, model_cls):
    spec = CHECKPOINTS[model]
    source = (
        weights_dir / model.replace("/", "--") / spec["revision"]
        if weights_dir
        else Path(
            snapshot_download(model, revision=spec["revision"], allow_patterns=list(spec["files"]))
        )
    )
    with TemporaryDirectory() as tmp:
        # Load only files authenticated by the pinned publisher tree.
        for name, expected in spec["files"].items():
            path = source / name
            with path.open("rb") as stream:
                if len(expected) == 64:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                else:
                    git_header = f"blob {path.stat().st_size}\0".encode("ascii")
                    actual = hashlib.sha1(git_header + stream.read()).hexdigest()
            if actual != expected:
                raise ValueError(f"Digest mismatch for {model}/{name}")
            (Path(tmp) / name).symlink_to(path.resolve())
        kwargs = {"use_fast": False} if processor_cls is AutoProcessor else {}
        processor = processor_cls.from_pretrained(tmp, local_files_only=True, **kwargs)
        network = model_cls.from_pretrained(tmp, local_files_only=True).eval()
    return processor, network


def rank_scores(scores, labels):
    if scores.ndim != 2 or len(scores) != len(labels) or not torch.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    ranks = []
    for row, label in zip(scores, labels, strict=True):
        # Count ties against the labeled item so a constant score cannot pass.
        ranks.append(int((row >= row[label]).sum()))
    return {
        "positive_indices": list(labels),
        "positive_ranks": ranks,
        "scores": [[round(s, 6) for s in row] for row in scores.tolist()],
        "recall_at_1": sum(rank == 1 for rank in ranks) / len(ranks),
        "recall_at_3": sum(rank <= 3 for rank in ranks) / len(ranks),
        "ndcg_at_3": sum(1 / math.log2(1 + rank) for rank in ranks if rank <= 3) / len(ranks),
    }


def text_retrieval(weights_dir):
    documents = list(PASSAGES)
    queries = [query for query, _ in QUERIES]
    labels = [label for _, label in QUERIES]
    for query, positive, distractor in HARD_CASES:
        queries.append(query)
        labels.append(len(documents))
        documents.extend((positive, distractor))

    encoder = "BAAI/bge-small-en-v1.5"
    tokenizer, network = load_model(encoder, weights_dir, AutoTokenizer, AutoModel)
    start = time.perf_counter()
    inputs = tokenizer(
        [*documents, *(QUERY_PREFIX + q for q in queries)], padding=True, return_tensors="pt"
    )
    vectors = torch.nn.functional.normalize(network(**inputs).last_hidden_state[:, 0])
    corpus = vectors[: len(documents)]
    scores = vectors[len(documents) :] @ corpus.T
    encoding_seconds = time.perf_counter() - start
    top_three = torch.argsort(scores, descending=True, stable=True)[:, :3]

    reranker = "BAAI/bge-reranker-v2-m3"
    tokenizer, network = load_model(
        reranker, weights_dir, AutoTokenizer, AutoModelForSequenceClassification
    )
    start = time.perf_counter()
    pairs = [
        (query, documents[i])
        for query, candidates in zip(queries, top_three, strict=True)
        for i in candidates.tolist()
    ]
    batch = tokenizer(pairs, padding=True, return_tensors="pt")
    logits = network(**batch).logits.view(len(queries), 3)
    reranking_seconds = time.perf_counter() - start
    # Retain the original order of the six unretrieved documents below the three finalists.
    final_order = torch.argsort(scores, descending=True, stable=True)
    final_order[:, :3] = top_three.gather(1, torch.argsort(logits, descending=True, stable=True))
    rank_values = torch.arange(len(documents), 0, -1).expand_as(final_order)
    final_scores = torch.zeros_like(final_order).scatter_(1, final_order, rank_values)
    final_metrics = rank_scores(final_scores, labels)
    del final_metrics["scores"]  # These are ordinal positions; the real candidate logits are below.

    pairs = [(q, doc) for q, pos, neg in HARD_CASES for doc in (pos, neg)]
    batch = tokenizer(pairs, padding=True, return_tensors="pt")
    hard_logits = network(**batch).logits.view(-1, 2).tolist()
    return {
        "queries": queries,
        "documents": documents,
        "query_prefix": QUERY_PREFIX,
        "encoder": {
            "model": encoder,
            "revision": CHECKPOINTS[encoder]["revision"],
            "elapsed_s": round(encoding_seconds, 4),
            "document_vectors_float32_bytes": corpus.numel() * 4,
            **rank_scores(scores, labels),
        },
        "reranker": {
            "model": reranker,
            "revision": CHECKPOINTS[reranker]["revision"],
            "elapsed_s": round(reranking_seconds, 4),
            "candidate_indices": top_three.tolist(),
            "candidate_logits": logits.tolist(),
            **final_metrics,
        },
        "lexical_pairs": [
            {"query": q, "positive_logit": pos, "distractor_logit": neg, "correct": pos > neg}
            for (q, _, _), (pos, neg) in zip(HARD_CASES, hard_logits, strict=True)
        ],
    }


def media_retrieval(model, weights_dir, audio_dir):
    processor, network = load_model(model, weights_dir, AutoProcessor, AutoModel)
    if model == "laion/clap-htsat-fused":
        import soundfile
        from scipy.signal import resample_poly

        queries = [q for q, _ in SOUNDS.values()]
        audio = []
        for name, (_, expected_sha) in SOUNDS.items():
            source = audio_dir / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha:
                raise ValueError(f"Unexpected ESC-50 audio for {name}")
            samples, rate = soundfile.read(source, dtype="float32")
            divisor = math.gcd(rate, 48000)
            audio.append(resample_poly(samples, 48000 // divisor, rate // divisor))
        names = list(SOUNDS)
        args = {"audios": audio, "sampling_rate": 48000}
    else:
        from skimage import data

        queries = list(PHOTOS.values())
        names = list(PHOTOS)
        args = {
            "images": [Image.fromarray(getattr(data, name)()).convert("RGB") for name in names],
            "padding": True,
        }
        if model.startswith("google/"):
            args.update(padding="max_length", max_length=64)
    start = time.perf_counter()
    if model.startswith("laion/"):
        # Text padding and waveform padding have different semantics in ClapProcessor.
        inputs = processor(text=queries, padding=True, return_tensors="pt")
        inputs.update(processor(return_tensors="pt", **args))
    else:
        inputs = processor(text=queries, return_tensors="pt", **args)
    output = network(**inputs)
    elapsed = time.perf_counter() - start
    vectors = output.audio_embeds if model.startswith("laion/") else output.image_embeds
    return {
        "model": model,
        "revision": CHECKPOINTS[model]["revision"],
        "queries": queries,
        "documents": names,
        "elapsed_s": round(elapsed, 4),
        "document_vectors_float32_bytes": vectors.numel() * 4,
        **rank_scores(output.logits_per_text, range(len(queries))),
    }


def gateway_retrieval(url):
    routes = {
        "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q8_0": 384,
        "embeddinggemma:300m": 768,
        "qwen3-embedding:0.6b": 1024,
    }
    headers = {"Authorization": "Bearer " + os.environ["INFERENCE_API_KEY"]}
    results = []
    with httpx.Client(
        base_url=local_url(url), headers=headers, trust_env=False, timeout=120
    ) as client:
        for name, dimensions in routes.items():
            route = catalog(client)[name]
            if route["backend"] != "ollama_http" or not route["available"]:
                raise ValueError(f"Expected a local Ollama route for {name}")
            identity = route["artifact_identity"]
            digest = identity["manifest_sha256"]
            row = {
                "model": name,
                "rows": [],
                "backend": route["backend"],
                "artifact_identity": {k: v for k, v in identity.items() if v is not None},
            }
            passed = embedding_check(client, name, dimensions, row)
            row["status"] = "passed" if passed else "failed"
            row["digest"] = "sha256:" + digest
            if catalog(client)[name]["artifact_identity"] != identity:
                raise ValueError(f"Build changed during evaluation for {name}")
            # Match the digest observed on the daemon itself after the request.
            with httpx.Client(
                base_url=local_url(route["endpoint"]), trust_env=False, timeout=10
            ) as daemon:
                show = daemon.post("/api/show", json={"model": name})
                show.raise_for_status()
                weight = re.search(
                    r"^FROM .*sha256[-:]([a-f0-9]{64})$", show.json()["modelfile"], re.M
                )
                if weight:
                    row["ollama_weight_sha256"] = weight[1]
                response = daemon.get("/api/ps")
                response.raise_for_status()
                if not any(
                    r["name"] == name and r["digest"].removeprefix("sha256:") == digest
                    for r in response.json()["models"]
                ):
                    raise ValueError(f"Runtime digest mismatch for {name}")
            row["completed_at"] = datetime.now(UTC).isoformat()
            results.append(row)
    return {"workload": "short_text_retrieval", "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["text", "clip", "siglip", "clap", "gateway"])
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8080")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--audio-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workload == "clap" and not args.audio_dir:
        parser.error("--audio-dir is required for clap")
    torch.set_num_threads(3)
    np.random.seed(17)
    torch.manual_seed(17)
    with torch.inference_mode():
        if args.workload == "gateway":
            result = gateway_retrieval(args.gateway_url)
        elif args.workload == "text":
            result = text_retrieval(args.weights_dir)
        else:
            model = {
                "clip": "openai/clip-vit-base-patch32",
                "siglip": "google/siglip2-base-patch16-224",
                "clap": "laion/clap-htsat-fused",
            }[args.workload]
            result = media_retrieval(model, args.weights_dir, args.audio_dir)
    versions = {p: version(p) for p in ("torch", "transformers", "scikit-image", "numpy")}
    args.output.write_text(
        json.dumps(
            {
                "finished_utc": datetime.now(UTC).isoformat(),
                "device": "gateway" if args.workload == "gateway" else "cpu",
                "versions": versions,
                **result,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
