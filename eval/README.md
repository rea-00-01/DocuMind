# Small manual evaluation

1. Use a text-based PDF whose contents you know. Put it in `data/pdfs/`.
2. Ask 3 questions answered directly in the PDF and record whether the right page appears in the sources.
3. Ask 2 questions the PDF cannot answer; the answer should say the documents do not establish it.
4. Ask 1 question using a synonym from the PDF (for example, "sales" when the text says "revenue").
5. Record the question, expected page/answer, actual answer, retrieved sources, and pass/fail.
6. Repeat after changing `TOP_K` or chunk settings.

This is a smoke evaluation, not a benchmark. Similarity scores are diagnostic only; V1 has no relevance threshold.