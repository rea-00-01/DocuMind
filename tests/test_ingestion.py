
import pytest
import pymupdf

from documind.ingestion import extract_pdf


def test_extract_pdf_preserves_page_numbers_and_source(tmp_path):
    pdf_path = tmp_path / "report.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "First page")
        document.new_page().insert_text((72, 72), "Second page")
        document.save(pdf_path)

    pages = extract_pdf(pdf_path)

    assert [page["metadata"] for page in pages] == [
        {"source": "report.pdf", "page": 1},
        {"source": "report.pdf", "page": 2},
    ]
    assert [page["text"] for page in pages] == ["First page", "Second page"]


def test_extract_pdf_rejects_documents_without_selectable_text(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    with pytest.raises(ValueError, match="No selectable text"):
        extract_pdf(pdf_path)
