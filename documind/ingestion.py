from pathlib import Path
import re

import pymupdf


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


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract non-empty pages and preserve their 1-based PDF page numbers."""
    pdf_path = Path(pdf_path)

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a readable PDF file: {pdf_path}")

    pages = []

    try:
        with pymupdf.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                text = clean_page_text(page.get_text("text", sort=True))

                if text:
                    pages.append(
                        {
                            "text": text,
                            "metadata": {
                                "source": pdf_path.name,
                                "page": page_number,
                            },
                        }
                    )
    except pymupdf.FileDataError as exc:
        raise ValueError(f"Could not read PDF file: {pdf_path}") from exc

    if not pages:
        raise ValueError(
            f"No selectable text found in {pdf_path.name}. "
            "Scanned PDFs need OCR, which V1 does not include."
        )

    return pages