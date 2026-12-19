import re


_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+")


def _choose_chunk_end(text: str, start: int, max_end: int) -> int:
    """Choose a paragraph, sentence, or word boundary without exceeding max_end."""
    window = text[start:max_end]
    minimum_length = max(1, int(len(window) * 0.55))

    # Prefer a paragraph boundary, if it is not too early in the chunk.
    paragraph_end = window.rfind("\n\n")
    if paragraph_end >= minimum_length:
        return start + paragraph_end

    # Otherwise prefer the last sentence boundary near the end of the chunk.
    sentence_ends = [
        match.end()
        for match in _SENTENCE_END.finditer(window)
        if match.end() >= minimum_length
    ]
    if sentence_ends:
        return start + sentence_ends[-1]

    # Fall back to a word boundary.
    word_end = window.rfind(" ")
    if word_end >= minimum_length:
        return start + word_end

    # A very long word or string has no usable boundary.
    return max_end


def chunk_pages(
    pages: list[dict],
    chunk_size: int,
    overlap: int,
) -> list[dict]:
    """
    Split page text into overlapping character chunks.

    Paragraph and sentence boundaries are preferred. Each chunk keeps the
    source page metadata, and chunks never combine text from different pages.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size")

    chunks = []

    for page in pages:
        raw_text = page["text"].replace("\r\n", "\n").replace("\r", "\n")
        raw_text = raw_text.replace("\u00a0", " ")

        # Keep blank lines as paragraph separators, while joining wrapped lines
        # within each paragraph.
        raw_paragraphs = re.split(r"\n\s*\n", raw_text)
        paragraphs = [
            re.sub(r"\s+", " ", paragraph).strip()
            for paragraph in raw_paragraphs
        ]
        paragraphs = [paragraph for paragraph in paragraphs if paragraph]
        text = "\n\n".join(paragraphs)

        if not text:
            continue

        start = 0

        while start < len(text):
            max_end = min(start + chunk_size, len(text))
            end = max_end

            if max_end < len(text):
                end = _choose_chunk_end(text, start, max_end)

            piece = text[start:end].strip()

            if piece:
                chunks.append(
                    {
                        "text": piece,
                        "metadata": dict(page["metadata"]),
                    }
                )

            if end >= len(text):
                break

            # Start the next chunk near the end of this one to retain context.
            next_start = max(start + 1, end - overlap)

            # Avoid beginning the next chunk in the middle of a word.
            if (
                next_start < len(text)
                and not text[next_start].isspace()
                and not text[next_start - 1].isspace()
            ):
                next_space = text.find(" ", next_start, end)
                if next_space == -1:
                    next_start = end
                else:
                    next_start = next_space + 1

            start = next_start

    return chunks       