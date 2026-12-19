# DocuMind V12

Local, document-grounded question answering over PDFs. DocuMind inspects each page, extracts and cleans selectable text with PyMuPDF, chunks text without crossing page boundaries, and retrieves relevant passages using FAISS dense search and BM25 lexical search. A cross-encoder reranks the candidates before a local Ollama model generates an answer with page citations.

Page inspection flags pages that may need OCR; it does not perform OCR. Summarization/agent routing, cloud LLMs, authentication, and multi-user deployment are not implemented.

## Requirements

- macOS with Python 3.11 or 3.12 and python3 available
- Ollama installed and running locally
- Internet access for first-time dependency and embedding-model downloads

## Setup (macOS, zsh)

Run from the project root:

    python3 --version
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    cp .env.example .env
    mkdir -p data/pdfs
    ollama pull llama3.2

If Ollama is not installed, install it from [ollama.com](https://ollama.com), start it, and run the pull command above. The first embedding run downloads BAAI/bge-small-en-v1.5.

Edit .env if needed. The Ollama model must appear in ollama list.

## Inspect PDFs and build the index

Put PDFs in `data/pdfs/`. Optionally create a sample PDF containing digital, scanned, and blank pages:

    source .venv/bin/activate
    python scripts/make_sample_pdf.py

Inspect every page in the PDFs directory:

    python -m documind.cli inspect

The report labels pages `digital`, `needs_ocr`, or `empty`. This is a heuristic based on extracted text and image coverage: flagged pages are not OCR-processed. During indexing, pages with selectable text are still indexed; pages without text are skipped.

Build or rebuild the index:

    python -m documind.cli index

Generated FAISS files and chunk metadata go to `data/index/`. PDFs, `.env`, and the generated index are excluded from Git.

## Search and ask a question

Retrieve and display passages without calling Ollama:

    python -m documind.cli search "What does the report say about revenue?"

Ask for a generated answer based on retrieved passages:

    python -m documind.cli ask "What does the report say about revenue?"

Answers include citations to source filenames and PDF pages. Search output shows the reranker score and dense cosine score. Scores are diagnostic, not calibrated confidence values; verify citations against the PDF.

## Optional HTTP API

    uvicorn documind.api:app --reload

In another terminal:

    curl -X POST http://127.0.0.1:8000/ask \
      -H 'Content-Type: application/json' \
      -d '{"question":"What does the report say about revenue?"}'

Build an index before using the API. It has no authentication and is for local development.

## Tests and evaluation

    python -m pip install pytest
    python -m pytest -q

Tests cover text cleaning, chunking, PDF extraction, and page detection; they do not call Ollama or download embedding/reranker models. See `eval/README.md` and `evaluation_guide.md` for manual evaluation guidance.

## Project structure

    documind/
      __init__.py
      config.py       Environment settings and validation
      ingestion.py    PyMuPDF extraction and conservative cleaning
      page_detection.py
                      Page labels based on extracted text and image coverage
      chunking.py     Page-local character chunks with overlap
      embeddings.py   BGE passage/query encoding
      retrieval.py    FAISS + BM25 candidate retrieval and cross-encoder reranking
      generation.py   Grounded Ollama chat request
      pipeline.py     Index and Q&A flow
      cli.py          inspect, index, search, and ask commands
      api.py          Optional local FastAPI endpoints
    scripts/make_sample_pdf.py
    tests/             Unit tests
    eval/README.md
    evaluation_guide.md
    data/pdfs/        Local PDFs (not committed)
    data/index/       Generated index (not committed)
    .env.example
    requirements.txt
    README.md

## Retrieval details

- Chunks retain PDF filename and 1-based page number and never cross page boundaries.
- Chunk size/overlap are characters, not tokens. Splitting prefers paragraphs and sentences, then words.
- BGE passage inputs have no instruction prefix. Queries use “Represent this sentence for searching relevant passages: ”. Both sides are L2-normalized, so FAISS inner product ranks cosine similarity.
- Search unions dense FAISS and BM25 lexical candidates, then reranks them with the configured cross-encoder (default: `BAAI/bge-reranker-base`). `RERANK_CANDIDATES` controls the candidate count and `TOP_K` controls the returned passages.
- The `search` command displays retrieved passages and scores without calling Ollama. For `ask`, Ollama receives only the top retrieved excerpts and is prompted to decline unsupported questions and cite [filename, p. N].

## Later review / limitations

- **OCR and scans:** Page inspection flags likely scanned pages, but OCR is not implemented. Pages without selectable text are skipped during indexing; an entirely textless PDF collection cannot produce an index.
- **Chunking:** current lengths are character-based. Compare token-aware and sentence-aware chunking on representative PDFs.
- **Retrieval threshold:** V1 returns up to `TOP_K`; reranker and dense scores are diagnostic, and no calibrated threshold rejects weak matches.
- **Generation:** prompting cannot prevent hallucinations; inspect citations and excerpts.
- **Persistence and security:** local FAISS files have no integrity checks, encryption, or access controls. The API has no authentication; do not expose it publicly.
- **Evaluation:** use eval/README.md, then build a labeled retrieval and answer-quality benchmark before making quality claims.
- **Scale and robustness:** FAISS `IndexFlatIP` is an exact linear scan, and BM25 scores the current chunk collection. V1 rebuilds the whole index and does not deduplicate or track source updates.
- **Platform fit:** native ML package support varies by Python/macOS/CPU architecture. If installation fails, use 64-bit Python 3.11/3.12 in a fresh virtual environment and inspect package install output.
