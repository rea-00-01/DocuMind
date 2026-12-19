from pathlib import Path
import re

import pymupdf

from documind.page_detection import classify_page, image_coverage


def clean_page_text(text: str) -> str:
    """Clean extraction noise while preserving paragraph breaks."""
    text = text.replace("\x00", " ")
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse repeated spaces/tabs, but keep newline characters.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the start/end of each line.
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)

    # Keep paragraph breaks, but collapse very large blank gaps.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def inspect_pdf(pdf_path: Path) -> list[dict]:
    """Return text, measurements and a label for EVERY page (1-based)."""
    pdf_path = Path(pdf_path)

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a readable PDF file: {pdf_path}")

    reports = []
    try:
        with pymupdf.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                text = clean_page_text(page.get_text("text", sort=True))
                chars = len("".join(text.split()))
                coverage = image_coverage(page)
                reports.append(
                    {
                        "page": page_number,
                        "text": text,
                        "chars": chars,
                        "image_coverage": coverage,
                        "label": classify_page(chars, coverage),
                    }
                )
    except pymupdf.FileDataError as exc:
        raise ValueError(f"Could not read PDF file: {pdf_path}") from exc

    return reports


def text_pages(source: str, reports: list[dict]) -> list[dict]:
    """Keep pages that have selectable text, in the shape the chunker expects."""
    return [
        {"text": r["text"], "metadata": {"source": source, "page": r["page"]}}
        for r in reports
        if r["text"]
    ]


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract non-empty pages and preserve their 1-based PDF page numbers."""
    pdf_path = Path(pdf_path)
    pages = text_pages(pdf_path.name, inspect_pdf(pdf_path))

    if not pages:
        raise ValueError(
            f"No selectable text found in {pdf_path.name}. "
            "Scanned PDFs need OCR, which is not implemented yet."
        )

    return pages
