# Rerun of the six failed local workloads

On 1 December 2026 both Nemotron routes passed the original short-text
extraction check after the gateway preserved Ollama's final-answer channel.
The other four builds reproduced their November results.

| Route | November 26 | December 1 | Observation |
|---|---:|---:|---|
| `nemotron-3-nano:30b` | 0/3 | **3/3, pass** | Ollama supplied all three exact answers. The old gateway moved each into `reasoning_content`. |
| `nemotron3:33b` | 0/3 | **3/3, pass** | The same channel error hid all three answers. |
| `gemma4:e2b` | 1/3 | 1/3 | The bay and carton-count requests reached 128 tokens before Ollama produced answer text. |
| `qwen3.6:27b` | 0/3 | 0/3 | All three requests reached 128 tokens with reasoning and an empty final answer. |
| `ministral-3:3b` | 2/3 | 2/3 | Both endpoints returned `**D-04**` for the bay. The required literal was `D-04`. |
| `gemma3:4b` | 37/40 fields, 5/8 pages | 37/40 fields, 5/8 pages | All eight responses met the JSON schema. Three values disagreed with the page labels. |

## What changed in serving

The gateway used the Nemotron family name to interpret unmarked text as a
reasoning prelude. Ollama's native chat API had already split the response
into `message.content` and `message.thinking`. For each Nemotron build,
direct Ollama returned `D-04`, `QP-82`, and `11` in its answer field and
ended with `stop`. The old gateway returned those strings as reasoning and
an empty answer. Its streaming path also discarded native thinking deltas.
[Ollama's thinking API](https://docs.ollama.com/capabilities/thinking).

The corrected gateway preserves the two channels for blocking and streamed
responses. Backends that emit raw template text retain their existing
reasoning and tool-call parsing. We compared reassembled streams on the
loading-bay case for both Nemotron builds, Gemma 4 E2B, and Qwen3.6 27B.
After the fix, the gateway matched both native fields on all four. The two
token-limited streams ended with `length` and an empty answer. The report
records reasoning lengths and equality checks, with only public answers
included as text. [Native and gateway comparisons](native-gateway-comparison.json).

## Qualification conditions

We used the same model manifest digests, prompts, labels, output limits,
sampling settings, native thinking defaults and thresholds as the November
runs. Requests went to an isolated gateway and Ollama 0.32.14 on the same
host, with substitution disabled. We tested baseline gateway `3c24ecf`
and corrected revision `9a3238f`.

- **Text extraction.** Each of five builds received the three original cases
  at a 4,096-token context, temperature 0, top-p 1, seed 17 and 128 output
  tokens. All three visible answers must match exactly after trimming
  whitespace. The patched gateway matched direct Ollama's answer, finish
  reason and output token count on all 15 cases.
  [Prompts and scored results](short-text-extraction.json).
- **Invoice extraction.** Gemma 3 4B received the original eight PNGs and
  schema through the streaming endpoint at a 32,768-token context, temperature
  0, top-p 1, seed 21 and 192 output tokens. A pass requires eight schema-valid
  responses, seven exact pages and 38 exact fields. Direct native calls with
  the same images and schema returned the same field values on every page.
  The model copied the gross total on the paid invoice, used a due date for
  a missing issue date and supplied USD on a page with no currency.
  [Scored pages and measurements](invoice-extraction.json).

To reproduce, follow the [text protocol](../local-route-checks/README.md)
with the five text IDs above. For the [invoice protocol](../gemma-document-extraction/README.md),
pass `--model gemma3:4b` to run the affected build alone. Use a new output
path for each run.
