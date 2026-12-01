# Invoice extraction and document OCR on the live gateway

The two workloads use the original eight synthetic English [invoice images and extraction labels](../gemma-document-extraction/cases.json). They measure different outputs. Invoice extraction scores five structured fields per page. Document OCR scores the printed text in reading order and the contents of line-item tables.

## Structured extraction results on December 1, 2026

Both Qwen builds passed the original gate. Each supplied USD on page 07, where the currency is missing. Their results matched the historical Gemma 3 12B result on these eight invoices. A missing currency still needs a review or abstention check.

| Qwen3-VL-8B-Instruct build | Schema-valid pages | Exact fields | Exact pages | p95 first token | p95 complete response |
|---|---:|---:|---:|---:|---:|
| [Ollama `qwen3-vl:8b-instruct`](qwen3-vl-8b-instruct-extraction.json) | 8/8 | 39/40 | 7/8 | 2.91 s | 3.51 s |
| [Publisher Q4_K_M with Q8_0 projector](qwen3-vl-8b-instruct-hf-q4_k_m-extraction.json) | 8/8 | 39/40 | 7/8 | 2.21 s | 2.89 s |

The local `qwen3-vl-8b-instruct-hf:q4_k_m` manifest contains the exact publisher GGUF and projector. The native Ollama distribution contains its own model and projector. Each result belongs to the manifest that served it. These runs used one observation per page on the shared gateway. [Component hashes](builds.json) · [Publisher release](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/f982a07559d4a2f6c8744d840bf6fccab30eea96).

## OCR results on December 1, 2026

| Identical prompts and page images | GLM-OCR | Gemma 3 12B |
|---|---:|---:|
| Completed full pages and table crops | 10/10 | 9/10 |
| Full-page character error rate | 53/1,391 (3.81%) | 820/1,391 (58.95%) |
| Full-page word error rate | 10/209 (4.78%) | 163/209 (77.99%) |
| Exact positional cells | 16/18 | 18/18 |
| Fully correct tables | 1/2 | 2/2 |
| Completed-request p95 first token / end to end | 1.78 / 2.03 s | 4.18 / 5.97 s |

GLM reproduced six pages exactly after whitespace normalization. On pages 02 and 04 it transcribed the label and value in each column together. The reference reads across each row. All eight pages retained the exact printed words and their counts. The two cell errors on page 01 omit an internal space in `Amount (USD)` and `USD 132.50`. The installed tag is `glm-ocr:bf16`. Ollama 0.32.14 reports `F16` with GGUF file type 1 for its weights. [GLM raw outputs and manifest digest](glm-ocr-bf16-ocr.json).

Gemma often included explanatory text. Its first page-05 request timed out after 242.86 seconds. The primary scores include that failure. A separate retry completed in 1.82 seconds with 48 character edits. The November structured extraction and this December plain OCR run used different prompts and scoring. [Gemma raw OCR outputs](gemma3-12b-ocr.json) · [Single-page retry](gemma3-page05-retry.json).

## Method

**Structured extraction.** The runner reuses the original Gemma request builder, strict JSON schema, prompt and scorer. The gate requires eight completed schema-valid responses, at least seven fully correct pages and at least 38 of 40 exact fields. A truncated or failed response earns zero. The November 26 Gemma 3 12B reference scored 39/40 fields and 7/8 exact pages. [Historical Gemma run](../gemma-document-extraction/README.md).

**OCR.** The [reference transcripts](ocr-references.json) were checked against the eight original PNGs before inference. Full-page text is read top to bottom, left to right across each row. All eight images use the publisher's `Text Recognition:` prompt. The two pages that have explicit line-item tables (01 and 08) additionally use `Table Recognition:` on fixed rectangular crops. Only the pixels and prompt are sent to the model. [GLM-OCR prompt documentation](https://ollama.com/library/glm-ocr).

The text scorer removes common HTML table and Markdown formatting, collapses whitespace and preserves case, punctuation and reading order. Character and word error rates are the total edit counts divided by the corresponding number of reference characters or words. Incomplete responses count as empty. The table scorer parses HTML or Markdown and compares each cell at its expected row and column. It also reports the number of predicted cells and fully correct tables. The table benchmark measures recognition after cropping. Layout detection requires a separate fixture. The OCR measurements are descriptive.

**Serving.** The runner verifies the selected route is available and points to the specified Ollama daemon. It verifies the installed tag advertises vision, requires the model ID in each response frame, disables model substitution and checks the running manifest digest after each completed request. The results contain raw answers and failure details. The [build inventory](builds.json) records the registry manifests and the publisher's Qwen GGUF component hashes. Both timings use the shared live gateway. The p95 values use completed requests and the nearest rank. Concurrency and thermal state were uncontrolled.

## Reproduce

Install the benchmark dependencies `httpx` and `Pillow`. Set `INFERENCE_ENGINE_API_KEY` in the environment if your gateway uses authentication. Choose an unused output filename for each new run. For structured extraction, run the same command with the desired vision model and `--task extraction`.

```sh
python scripts/benchmark_multimodal_invoices.py \
  --gateway-url http://127.0.0.1:8080 --ollama-url http://127.0.0.1:11434 \
  --gateway-revision "$GATEWAY_COMMIT" --model glm-ocr:bf16 --task ocr \
  --output /tmp/glm-ocr-invoices.json
```

To reproduce the publisher build, fetch both verified files with `python scripts/model_portfolio.py download Qwen/Qwen3-VL-8B-Instruct-GGUF --variant Q4_K_M`. For each file, post its contents to Ollama's `/api/blobs/sha256:<digest>`. Create the model with `POST /api/create`, setting `model` to `qwen3-vl-8b-instruct-hf:q4_k_m` and mapping each original filename to `sha256:<digest>` under `files`. The [build inventory](builds.json) supplies both filenames and hashes. [Ollama create API](https://docs.ollama.com/api/create).
