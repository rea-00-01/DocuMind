# DocuMind V1

Local, document-grounded question answering over text-based PDFs. V1 extracts each page with PyMuPDF, conservatively cleans text, chunks within page boundaries, embeds with BAAI/bge-small-en-v1.5, retrieves with exact FAISS inner-product search, and asks a local Ollama model to answer from retrieved excerpts with page citations.

Scanned PDFs and OCR, summarization/agent routing, cloud LLMs, authentication, and multi-user deployment are not implemented.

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

## Add a PDF and build the index

Copy a selectable-text PDF into data/pdfs/, then run:

    source .venv/bin/activate
    python -m documind.cli index

Generated FAISS files go to data/index/. PDFs, .env, and the index are excluded from Git.

## Ask a question

    python -m documind.cli ask "What does the report say about revenue?"

The answer includes retrieved source pages and similarity scores. Verify citations against the PDF; retrieved excerpts do not guarantee a correct answer.

## Optional HTTP API

    uvicorn documind.api:app --reload

In another terminal:

    curl -X POST http://127.0.0.1:8000/ask \
      -H 'Content-Type: application/json' \
      -d '{"question":"What does the report say about revenue?"}'

Build an index before using the API. It has no authentication and is for local development.

## Tests and small evaluation

    python -m pip install pytest
    python -m pytest -q

See eval/README.md for a small manual question set. Unit tests cover cleaning and chunk/page metadata; they do not call Ollama or download embeddings.

## Project structure

    documind/
      __init__.py
      config.py       Environment settings and validation
      ingestion.py    PyMuPDF extraction and conservative cleaning
      chunking.py     Page-local character chunks with overlap
      embeddings.py   BGE passage/query encoding
      retrieval.py    FAISS IndexFlatIP build/search/save/load
      generation.py   Grounded Ollama chat request
      pipeline.py     Index and Q&A flow
      cli.py          index and ask commands
      api.py          Optional local FastAPI endpoints
    tests/test_core.py
    eval/README.md
    data/pdfs/        Local PDFs (not committed)
    data/index/       Generated index (not committed)
    .env.example
    requirements.txt
    README.md

## Retrieval details

- Chunks retain PDF filename and 1-based page number and never cross page boundaries.
- Chunk size/overlap are characters, not tokens. Splitting prefers paragraphs and sentences, then words.
- BGE passage inputs have no instruction prefix. Queries use “Represent this sentence for searching relevant passages: ”. Both sides are L2-normalized, so IndexFlatIP ranks cosine similarity. Search compares against every vector.
- Ollama gets only the top retrieved excerpts and is prompted to decline unsupported questions and cite [filename, p. N].

## Later review / limitations

- **OCR and scans:** V1 skips pages with no extracted text and errors if a PDF has no selectable text. OCR is out of scope.
- **Chunking:** current lengths are character-based. Compare token-aware and sentence-aware chunking on representative PDFs.
- **Retrieval threshold:** V1 returns up to TOP_K; scores are diagnostic and no calibrated threshold rejects weak matches.
- **Generation:** prompting cannot prevent hallucinations; inspect citations and excerpts.
- **Persistence and security:** local FAISS files have no integrity checks, encryption, or access controls. The API has no authentication; do not expose it publicly.
- **Evaluation:** use eval/README.md, then build a labeled retrieval and answer-quality benchmark before making quality claims.
- **Scale and robustness:** IndexFlatIP is an exact linear scan. V1 rebuilds the whole index and does not deduplicate or track source updates.
- **Platform fit:** native ML package support varies by Python/macOS/CPU architecture. If installation fails, use 64-bit Python 3.11/3.12 in a fresh virtual environment and inspect package install output.
