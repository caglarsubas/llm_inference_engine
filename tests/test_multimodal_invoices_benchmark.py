import json

from scripts import benchmark_multimodal_invoices as invoices


def test_ocr_scoring_preserves_case_punctuation_and_reading_order():
    assert (
        invoices.rendered_text(
            "# INVOICE\n\n| Label | CHF |\n| --- | --- |\n| **Balance** | 1'425.40 |"
        )
        == "INVOICE Label CHF Balance 1'425.40"
    )
    assert invoices.edit_distance("Amount 1'425.40", "amount 1425.40") == 2
    assert invoices.edit_distance(["A", "B"], ["B", "A"]) == 2


def test_table_cells_keep_coordinates_and_escaped_characters():
    assert invoices.table_cells(
        "<table><tr><th>Item</th><th>USD</th></tr><tr><td>A &amp; B</td><td></td></tr></table>"
    ) == [["Item", "USD"], ["A & B", ""]]
    assert invoices.table_cells("| Item | USD |\n| --- | ---: |\n| A | 1 |") == [
        ["Item", "USD"],
        ["A", "1"],
    ]


def test_receipts_match_fixtures_and_scores():
    fixture = json.loads(invoices.invoices.FIXTURE.read_bytes())
    references = json.loads(invoices.REFERENCES.read_bytes())
    receipts = sorted(invoices.REFERENCES.parent.glob("*-ocr.json"))
    receipts.extend(sorted(invoices.REFERENCES.parent.glob("*-extraction.json")))
    assert receipts
    for path in receipts:
        report = json.loads(path.read_bytes())
        (evidence,) = report["results"]
        assert evidence["backend"] == "ollama_http"
        assert len(invoices.invoices.manifest_digest(evidence["digest"])) == 64
        assert evidence["fixture_sha256"] == invoices.invoices.sha256(
            invoices.invoices.FIXTURE.read_bytes()
        )
        assert evidence["summary"] == invoices.summarize(
            evidence["rows"], evidence["task"], fixture
        )
        if evidence["task"] == "ocr":
            assert report["workload"] == "document_ocr"
            assert evidence["status"] == "measured"
            assert evidence["ocr_references_sha256"] == invoices.invoices.sha256(
                invoices.REFERENCES.read_bytes()
            )
            assert len(evidence["rows"]) == len(fixture["cases"]) + sum(
                "table" in r for r in references.values()
            )
            for row in evidence["rows"]:
                reference = references[row["case"]]
                if row["kind"] == "table":
                    rescored = dict(row)
                    invoices.score_table(rescored, reference["table"])
                    assert rescored == row
                else:
                    expected = invoices.normalized(reference["text"])
                    predicted = invoices.rendered_text(row["content"]) if row["completed"] else ""
                    assert row["character_edits"] == invoices.edit_distance(expected, predicted)
                    assert row["word_edits"] == invoices.edit_distance(
                        expected.split(), predicted.split()
                    )
        else:
            assert report["workload"] == fixture["workload"]
            assert evidence["status"] == ("passed" if evidence["summary"]["passed"] else "failed")
            for case, row in zip(fixture["cases"], evidence["rows"], strict=True):
                assert row["case"] == case["id"]
                rescored = dict(row)
                invoices.invoices.score(rescored, case["expected"])
                assert rescored == row
