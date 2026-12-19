"""Decide, page by page, whether a PDF page needs OCR."""
import pymupdf

# Starting guesses: tune them using the output of `inspect` on your own PDFs.
MIN_TEXT_CHARS = 100
MIN_IMAGE_COVERAGE = 0.5


def image_coverage(page: pymupdf.Page) -> float:
    """Approximate fraction (0 to 1) of the visible page covered by images."""
    covered = 0.0
    for info in page.get_image_info():
        # Image boxes ignore page rotation, so rotate them before clipping.
        box = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
        visible = box & page.rect
        if not visible.is_empty:
            covered += visible.width * visible.height
    # Areas are summed, so overlapping images can be counted twice; cap at 1.
    return min(1.0, covered / (page.rect.width * page.rect.height))


def classify_page(text_chars: int, coverage: float) -> str:
    """Return 'needs_ocr', 'empty' or 'digital'."""
    if text_chars == 0:
        return "needs_ocr" if coverage > 0 else "empty"
    if text_chars < MIN_TEXT_CHARS and coverage >= MIN_IMAGE_COVERAGE:
        return "needs_ocr"
    return "digital"
 