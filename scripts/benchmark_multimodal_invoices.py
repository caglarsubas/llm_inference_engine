"""Score an installed Ollama vision route on invoice extraction or OCR through the live gateway."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import httpx

if __package__:
    from . import benchmark_gemma_document_extraction as invoices
else:
    import benchmark_gemma_document_extraction as invoices

REFERENCES = invoices.FIXTURE.parent.parent / "multimodal-invoices/ocr-references.json"


def normalized(text):
    return " ".join(text.split())


def rendered_text(answer):
    # Discard HTML and Markdown formatting. Preserve printed case, punctuation and word order.
    text = re.sub(r"</?(?:table|thead|tbody|tfoot|th|td|tr|p|br)\b[^>]*>", " ", answer, flags=re.I)
    text = re.sub(r"^\s*#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$", "", text, flags=re.M)
    return normalized(unescape(text).replace("**", "").replace("|", " "))


def edit_distance(reference, predicted):
    previous = list(range(len(predicted) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(predicted, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


class TableParser(HTMLParser):
    """Read explicit cells in row order. A missing cell never shifts into another row."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(normalized("".join(self.cell)))
            self.cell = None


def table_cells(answer):
    parser = TableParser()
    parser.feed(answer)
    if parser.rows:
        return parser.rows
    return [
        [rendered_text(cell) for cell in line.strip().strip("|").split("|")]
        for line in answer.splitlines()
        if "|" in line and not re.fullmatch(r"[\s|:-]+", line)
    ]


def score_table(row, reference):
    cells = table_cells(row["content"] if row["completed"] else "")
    row.update(
        parsed_cells=cells,
        exact_table=cells == reference,
        expected_cells=sum(map(len, reference)),
        predicted_cells=sum(map(len, cells)),
        exact_cells=sum(
            i < len(cells) and j < len(cells[i]) and value == cells[i][j]
            for i, values in enumerate(reference)
            for j, value in enumerate(values)
        ),
    )


def ocr_request(model, image, prompt):
    payload = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "seed": 21,
        "top_p": 1,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(image).decode()
                        },
                    },
                ],
            }
        ],
    }
    return payload


def crop_table(image, box):
    from PIL import Image  # Only the OCR table workload needs Pillow.

    output = io.BytesIO()
    with Image.open(io.BytesIO(image)) as source:
        source.crop(box).save(output, "PNG")
    return output.getvalue()


def summarize(rows, task, fixture):
    totals = {"requests": len(rows), "completed": sum(row["completed"] for row in rows)}
    for metric in ("ttft_s", "gateway_latency_s"):
        values = sorted(row[metric] for row in rows if row["completed"] and row[metric] is not None)
        totals[f"p95_{metric}"] = values[math.ceil(0.95 * len(values)) - 1] if values else None
    if task == "extraction":
        thresholds = fixture["thresholds"]
        totals.update(
            schema_valid_pages=sum(row["schema_valid"] for row in rows),
            exact_fields=sum(row["exact_fields"] for row in rows),
            exact_pages=sum(row["exact_page"] for row in rows),
            reference_fields=len(fixture["cases"]) * len(fixture["fields"]),
        )
        totals["passed"] = all(totals[key] >= count for key, count in thresholds.items())
    else:
        text = [r for r in rows if r["kind"] == "text"]
        tables = [r for r in rows if r["kind"] == "table"]
        for key in ("character_edits", "reference_chars", "word_edits", "reference_words"):
            totals[key] = sum(r[key] for r in text)
        for key in ("exact_cells", "predicted_cells", "expected_cells"):
            totals[key] = sum(r[key] for r in tables)
        totals.update(
            character_error_rate=totals["character_edits"] / totals["reference_chars"],
            word_error_rate=totals["word_edits"] / totals["reference_words"],
            exact_tables=sum(r["exact_table"] for r in tables),
            tables=len(tables),
        )
    return totals


def run(gateway, daemon, model, task, revision):
    fixture = json.loads(invoices.FIXTURE.read_bytes())
    references = json.loads(REFERENCES.read_bytes())
    routes = gateway.get("/v1/models.data").raise_for_status().json()["data"]
    route = next((r for r in routes if r["id"] == model and r["available"]), None)
    if (
        not route
        or route["backend"] != "ollama_http"
        or (route["endpoint"].rstrip("/") != str(daemon.base_url).rstrip("/"))
    ):
        raise ValueError(f"Missing advertised live Ollama route for {model}")
    tags = daemon.get("/api/tags").raise_for_status().json()["models"]
    tag = next(t for t in tags if t["name"] == model)
    digest = invoices.manifest_digest(tag["digest"])
    show = daemon.post("/api/show", json={"model": model}).raise_for_status().json()
    if "vision" not in show.get("capabilities", []):
        raise ValueError(f"{model} lacks an explicit vision capability")
    schema = invoices.extraction_schema(fixture["fields"])
    result = {
        "started_at": invoices.utc(),
        "gateway_revision": revision,
        "model": model,
        "task": task,
        "fixture_sha256": invoices.sha256(invoices.FIXTURE.read_bytes()),
        "ollama_version": daemon.get("/api/version").raise_for_status().json()["version"],
        "backend": "ollama_http",
        "digest": "sha256:" + digest,
        "quantization": tag["details"]["quantization_level"],
        "capabilities": show["capabilities"],
        "model_substitution": "off",
        "temperature": 0,
        "top_p": 1,
        "seed": 21,
        "rows": [],
    }
    if task == "extraction":
        result.update(prompt=invoices.PROMPT, response_schema=schema, max_tokens=192)
    else:
        result.update(
            ocr_references_sha256=invoices.sha256(REFERENCES.read_bytes()), max_tokens=1024
        )
    for case in fixture["cases"]:
        image = (invoices.FIXTURE.parent / case["image"]).read_bytes()
        if invoices.sha256(image) != case["sha256"]:
            raise ValueError(f"Fixture hash mismatch for {case['id']}")
        ref = references[case["id"]]
        if task == "extraction":
            requests = [("extraction", invoices.extraction_request(model, image, schema))]
        else:
            requests = [("text", ocr_request(model, image, "Text Recognition:"))]
            if "table_box" in ref:
                cropped = crop_table(image, ref["table_box"])
                requests.append(("table", ocr_request(model, cropped, "Table Recognition:")))
        for kind, payload in requests:
            row = invoices.consume(gateway, model, payload)
            row.update(
                case=case["id"], kind=kind, prompt=payload["messages"][0]["content"][0]["text"]
            )
            if row["completed"]:
                running = daemon.get("/api/ps").raise_for_status().json()["models"]
                resident = [r for r in running if r["name"] == model]
                if len(resident) != 1 or invoices.manifest_digest(resident[0]["digest"]) != digest:
                    raise ValueError(f"Runtime could not confirm the installed build of {model}")
                row["context_length"] = resident[0].get("context_length")
            answer = row["content"] if row["completed"] else ""
            if kind == "extraction":
                invoices.score(row, case["expected"])
            elif kind == "text":
                ref_text, text = normalized(ref["text"]), rendered_text(answer)
                row.update(
                    character_edits=edit_distance(ref_text, text),
                    reference_chars=len(ref_text),
                    word_edits=edit_distance(ref_text.split(), text.split()),
                    reference_words=len(ref_text.split()),
                )
            else:
                score_table(row, ref["table"])
            result["rows"].append(row)
            print(model, case["id"], kind, row["completed"], flush=True)
    result["completed_at"] = invoices.utc()
    result["summary"] = summarize(result["rows"], task, fixture)
    if task == "extraction":
        result["status"] = "passed" if result["summary"]["passed"] else "failed"
        workload = fixture["workload"]
    else:
        result["status"] = "measured"
        workload = "document_ocr"
    return {"workload": workload, "results": [result]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--gateway-revision", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=["extraction", "ocr"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not re.fullmatch("[a-f0-9]{40}", args.gateway_revision):
        parser.error("Provide a new output path and a full gateway Git commit")
    headers = {"x-engine-model-substitution": "off"}
    if key := os.environ.get("INFERENCE_ENGINE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    with (
        httpx.Client(
            base_url=args.gateway_url, headers=headers, trust_env=False, timeout=240
        ) as gw,
        httpx.Client(base_url=args.ollama_url, trust_env=False, timeout=30) as daemon,
    ):
        result = run(gw, daemon, args.model, args.task, args.gateway_revision)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
