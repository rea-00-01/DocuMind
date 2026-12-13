import pytest
from documind.chunking import chunk_pages
from documind.ingestion import clean_page_text

def test_cleaning_is_conservative():
    assert clean_page_text("  Revenue\u00a0 grew.  \n\n\nProfit fell.  ") == "Revenue grew.\n\nProfit fell."

def test_chunks_retain_page_citation_and_size():
    pages = [{"text": " ".join(["revenue"] * 80), "metadata": {"source": "report.pdf", "page": 3}}]
    chunks = chunk_pages(pages, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 100 for c in chunks)
    assert all(c["metadata"] == {"source": "report.pdf", "page": 3} for c in chunks)

def test_chunk_settings_are_checked():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=100, overlap=100)
