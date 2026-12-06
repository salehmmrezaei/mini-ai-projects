import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from financial_document_intelligence import cli as main
from financial_document_intelligence.exporter import JSONExporter


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_export_unicode(tmp_path):
    target = tmp_path / "nested" / "result.json"
    JSONExporter().write({"value": "1220.00", "quote": "€1.220,00"}, target)
    assert load(target) == {"value": "1220.00", "quote": "€1.220,00"}
    assert "€" in target.read_text(encoding="utf-8")


def test_no_overwrite(tmp_path):
    target = tmp_path / "result.json"
    exporter = JSONExporter()
    exporter.write({"value": 1}, target)
    with pytest.raises(FileExistsError):
        exporter.write({"value": 2}, target)
    assert load(target) == {"value": 1}
    assert list(tmp_path.iterdir()) == [target]


def test_explicit_overwrite(tmp_path):
    target = tmp_path / "result.json"
    exporter = JSONExporter()
    exporter.write({"value": 1}, target)
    exporter.write({"value": 2}, target, overwrite=True)
    assert load(target) == {"value": 2}


def test_nonfinite_json_rejected(tmp_path):
    target = tmp_path / "result.json"
    with pytest.raises(ValueError):
        JSONExporter().write({"value": float("nan")}, target)
    assert not target.exists()


def test_input_path_protected(tmp_path):
    source = tmp_path / "input.pdf"
    source.write_bytes(b"original")
    assert main.main([str(source), "-o", str(source), "--overwrite"]) == 2
    assert source.read_bytes() == b"original"


def test_diagnostics_path_collision(tmp_path):
    source = tmp_path / "input.pdf"
    output = tmp_path / "result.json"
    assert main.main([str(source), "-o", str(output), "--diagnostics", str(output)]) == 2
    assert not output.exists()


def test_missing_file(tmp_path):
    source = tmp_path / "absent.pdf"
    assert main.main([str(source)]) == 2
    result = load(tmp_path / "absent.pdf.result.json")
    assert result["status"] == "failed"
    assert result["error"]["stage"] == "input_validation"


def test_unsupported_type(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("test")
    assert main.main([str(source)]) == 2
    assert "PDF files only" in load(tmp_path / "sample.txt.result.json")["error"]["message"]


def test_corrupt_document_error(tmp_path, monkeypatch):
    source = tmp_path / "broken.pdf"
    source.write_bytes(b"broken pdf")
    orchestrator = Mock()
    orchestrator.process_document.side_effect = ValueError("internal PDF exception")
    monkeypatch.setattr(main, "build_components", lambda args: (orchestrator, None, None, None, None, "local"))
    diagnostics = tmp_path / "debug.json"
    assert main.main([str(source), "--diagnostics", str(diagnostics)]) == 2
    result = load(tmp_path / "broken.pdf.result.json")
    assert result["error"]["stage"] == "document_processing"
    assert "internal PDF exception" not in json.dumps(result)
    assert load(diagnostics)["exception"]["message"] == "internal PDF exception"


def fake_components():
    # Exercise the real validation implementation, with mocked processing stages.
    from financial_document_intelligence.schemas import InvoiceData
    from financial_document_intelligence.validation.validator import FinancialValidator
    def field(value, quote):
        return {"value": value, "evidence": {"page_number": 1, "source": "text", "quote": quote}}
    data = InvoiceData.model_validate({"invoice_number": field("INV-1", "Invoice number: INV-1")})
    orchestrator, classifier, extractor, tracker = Mock(), Mock(), Mock(), Mock()
    pages = [{"page_number": 1, "text": "Invoice number: INV-1", "extraction_method": "native"}]
    orchestrator.process_document.return_value = pages
    classifier.classify.return_value.model_dump.return_value = {"document_type": "invoice", "reason": "Invoice number"}
    page = SimpleNamespace(page_number=1, status="processed", extraction_issues=[], evidence_issues=[], rule_evidence_issues=[], hybrid_issues=[])
    extraction = Mock(data=data, page_results=[page], merge_issues=[])
    extraction.model_dump.return_value = {"page_results": [{"raw_response": {"private": "example"}}]}
    extractor.process_document.return_value = extraction
    tracker.get_source_candidates.return_value = [pages[0]["text"]]
    tracker.iter_extracted_fields.return_value = iter([("invoice_number", data.invoice_number)])
    validator = FinancialValidator()
    return orchestrator, classifier, extractor, tracker, validator, "local"


def test_final_output_excludes_diagnostics(tmp_path, monkeypatch):
    source = tmp_path / "invoice.pdf"
    source.touch()
    monkeypatch.setattr(main, "build_components", lambda args: fake_components())
    assert main.main([str(source)]) == 1
    result = load(tmp_path / "invoice.pdf.result.json")
    assert result["status"] == "incomplete"
    assert result["data"]["invoice_number"]["value"] == "INV-1"
    assert result["summary"]["supported_fields"] == 1
    assert "page_contexts" not in result and "raw_response" not in json.dumps(result)


def test_opt_in_diagnostics(tmp_path, monkeypatch):
    source = tmp_path / "invoice.pdf"
    source.touch()
    monkeypatch.setattr(main, "build_components", lambda args: fake_components())
    target = tmp_path / "debug.json"
    assert main.main([str(source), "--diagnostics", str(target), "--month-first"]) == 1
    debug = load(target)
    assert debug["page_contexts"][0]["page_number"] == 1
    assert debug["extraction"]["page_results"][0]["raw_response"]["private"] == "example"
    assert debug["policies"]["day_first"] is False


def test_unknown_document(tmp_path, monkeypatch):
    source = tmp_path / "unknown.pdf"
    source.touch()
    components = fake_components()
    components[1].classify.return_value.model_dump.return_value = {"document_type": "unknown", "reason": "Unrecognized"}
    monkeypatch.setattr(main, "build_components", lambda args: components)
    assert main.main([str(source)]) == 2
    result = load(tmp_path / "unknown.pdf.result.json")
    assert result["classification"]["document_type"] == "unknown"
    components[2].process_document.assert_not_called()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_timeout(value):
    with pytest.raises(SystemExit) as exc:
        main.parse_args(["input.pdf", "--timeout", value])
    assert exc.value.code == 2
