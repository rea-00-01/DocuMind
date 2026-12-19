"""Create a 4-page PDF: digital, scanned, scanned with a stamp, blank."""
from pathlib import Path

import pymupdf

OUTPUT = Path("data/pdfs/step1_sample.pdf")
BODY = "The annual revenue of Example Ltd grew by 12 percent. " * 6


def main() -> None:
    # Render a text page to a picture to imitate a scan.
    with pymupdf.open() as temp:
        page = temp.new_page()
        page.insert_textbox((72, 72, 520, 500), "SCANNED: " + BODY, fontsize=12)
        scan = page.get_pixmap(dpi=150).tobytes("png")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        doc.new_page().insert_textbox((72, 72, 520, 500), BODY)
        page = doc.new_page()
        page.insert_image(page.rect, stream=scan)
        page = doc.new_page()
        page.insert_image(page.rect, stream=scan)
        page.insert_text((72, 800), "Received 2026")
        doc.new_page()
        doc.save(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
 