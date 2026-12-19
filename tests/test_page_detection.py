import pymupdf
import pytest

from documind.ingestion import inspect_pdf
from documind.page_detection import classify_page, image_coverage


@pytest.mark.parametrize(
    "chars, coverage, expected",
    [
        (0, 0.0, "empty"),
        (0, 0.1, "needs_ocr"),
        (20, 0.9, "needs_ocr"),
        (20, 0.1, "digital"),
        (500, 1.0, "digital"),
    ],
)
def test_classify_page(chars, coverage, expected):
    assert classify_page(chars, coverage) == expected


def _picture() -> pymupdf.Pixmap:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pixmap.clear_with(200)
    return pixmap


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_full_page_image_is_covered_even_when_rotated(rotation):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(page.rect, pixmap=_picture(), keep_proportion=False)
        page.set_rotation(rotation)
        assert image_coverage(page) == pytest.approx(1.0, abs=0.01)


def test_inspect_reports_every_page(tmp_path):
    path = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Digital text")
        page = doc.new_page()
        page.insert_image(page.rect, pixmap=_picture(), keep_proportion=False)
        doc.new_page()
        doc.save(path)

    assert [r["label"] for r in inspect_pdf(path)] == ["digital", "needs_ocr", "empty"]
