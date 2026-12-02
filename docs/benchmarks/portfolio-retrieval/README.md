# Text, image and sound retrieval qualification

On December 1, 2026, the authenticated local inference gateway returned six finite, nonzero vectors per model. BGE-small Q8_0, EmbeddingGemma 300M and Qwen3 Embedding 0.6B each ranked the correct passage first for all three English queries. Their vectors had 384, 768 and 1,024 dimensions respectively. The BGE GGUF weight SHA-256 matched the selected CompendiumLabs Q8_0 file. The runner checked the route identity before and after each request and matched the resident Ollama digest. The gateway received the original raw queries without a prefix. [Gateway measurements](gateway.json) · [Original fixture](../../../scripts/qualify_local_model_routes.py)

The separate CPU tests use publisher checkpoints. The text fixture combines the gateway cases with three questions containing lexical distractors from the earlier MiniLM evaluation. Each query has one relevant item among nine passages. BGE-small applies the publisher's query instruction and encodes documents without a prefix. It retrieves three candidates, then the BGE cross-encoder reranks those same candidates. Recall@1, recall@3 and nDCG@3 use the original corpus labels. The lexical pair test additionally scores both alternatives for each hard question, including candidates excluded by retrieval. [MiniLM comparison fixture](../../MODEL_PORTFOLIO_RESEARCH.md) · [BGE query instruction](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md)

On the six queries, BGE-small retrieved all six positives in the top three and placed five first. Reranking preserved every positive rank, including the avocado answer at rank two. nDCG@3 was 0.9385 both before and after reranking. The CPU batch took 0.039 s for embedding and 0.440 s for reranking 18 pairs. The nine 384-dimensional document vectors occupied 13,824 bytes in float32. In the separate lexical pair comparison, BGE-reranker preferred the correct answer twice out of three, compared with one of three in the earlier MiniLM run. These results support keeping the cross-encoder optional for this workload. [Queries, candidates, logits and timings](text.json)

CLIP and SigLIP2 receive the same five labeled photographs and captions from scikit-image. CLAP receives five labeled ESC-10 recordings resampled to 48 kHz. Each query must retrieve its corresponding item from the five candidates. The script records every score and expected index. Latencies cover preprocessing and a single forward pass on three CPU threads, excluding model loading and fixture decoding. The float32 vector footprint excludes metadata and search-index overhead. These small fixtures measure basic behavior. [scikit-image sample data](https://scikit-image.org/docs/0.25.x/api/skimage.data.html) · [Pinned ESC-50 labels](https://github.com/karoldvl/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv)

| CPU checkpoint and task | Correct at rank 1 | Batch time | Five stored vectors | Evidence |
|---|---:|---:|---:|---|
| CLIP image search | 5/5 | 0.092 s | 10,240 B | [Scores](clip.json) |
| SigLIP2 image search | 5/5 | 0.316 s | 15,360 B | [Scores](siglip.json) |
| CLAP audio search | 5/5 | 0.199 s | 10,240 B | [Scores](clap.json) |

## Reproduce the checks

Use Python 3.12 and an isolated environment. The benchmark verifies each model file against its pinned Hub revision before loading it. The manifest records Git blob IDs for ordinary files and SHA-256 for LFS files. The script fetches the selected files by default. For an offline run, set `HF_HUB_OFFLINE=1` with a populated Hub cache, or use `--weights-dir DIR` with snapshots under `DIR/ORG--NAME/REVISION/`. [Checkpoint files](checkpoint-files.json) · [Benchmark](../../../scripts/benchmark_portfolio_retrieval.py)

```bash
uv venv --python 3.12 /tmp/portfolio-retrieval
uv pip install --python /tmp/portfolio-retrieval/bin/python \
  'torch==2.8.0' 'transformers==4.56.2' 'scikit-image==0.25.2' \
  'numpy==2.5.5' sentencepiece pillow scipy soundfile httpx
runner=/tmp/portfolio-retrieval/bin/python
for workload in text clip siglip; do
  "$runner" scripts/benchmark_portfolio_retrieval.py "$workload" --output "/tmp/$workload.json"
done

audio_dir=$(mktemp -d)
source_url=https://raw.githubusercontent.com/karoldvl/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio
for clip in 1-100032-A-0 1-172649-A-40 1-26143-A-21 1-28135-A-11 1-26806-A-1; do
  curl --fail --location "$source_url/$clip.wav" --output "$audio_dir/$clip.wav"
done
"$runner" scripts/benchmark_portfolio_retrieval.py clap --audio-dir "$audio_dir" --output /tmp/clap.json
```

For the gateway reproduction, install the three tags in `gateway.json`, set `INFERENCE_API_KEY` to an authorized local gateway key and run the following command.

```bash
"$runner" scripts/benchmark_portfolio_retrieval.py gateway --gateway-url http://127.0.0.1:8080 --output /tmp/gateway.json
```
