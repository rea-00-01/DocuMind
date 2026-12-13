from pathlib import Path
from documind.chunking import chunk_pages
from documind.config import settings
from documind.generation  import answer_question
from documind.ingestion import extract_pdf
from documind.retrieval import VectorIndex

def build_index(pdf_dir: Path | None = None, index_dir: Path | None = None) -> int:
    settings.validate()
    source_dir = pdf_dir or settings.pdf_dir
    destination = index_dir or settings.index_dir
    files = sorted(source_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDF files found in {source_dir}")
    chunks = []
    for pdf in files:
        chunks.extend(chunk_pages(extract_pdf(pdf), settings.chunk_size, settings.chunk_overlap))
    vector_index = VectorIndex(settings.embedding_model)
    vector_index.build(chunks)
    vector_index.save(destination)
    return len(chunks)

def load_index(index_dir: Path | None = None) -> VectorIndex:
    return VectorIndex.load(index_dir or settings.index_dir, settings.embedding_model)

def ask(question: str, index: VectorIndex | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty")
    vector_index = index or load_index()
    hits = vector_index.search(
        question,
        settings.top_k,
        settings.reranker_model,
        settings.rerank_candidates,
    )
    answer = answer_question(question, hits, settings.ollama_base_url, settings.ollama_model,
                             settings.max_context_chars)
    sources_by_page = {}

    for hit in hits:
        metadata = hit["metadata"]
        key = (metadata["source"], metadata["page"])

        if key not in sources_by_page:
            sources_by_page[key] = {
                "source": metadata["source"],
                "page": metadata["page"],
                "score": round(hit["score"], 4),
                "excerpts": [],
            }

        sources_by_page[key]["excerpts"].append(hit["text"])

    return {
        "answer": answer,
        "sources": list(sources_by_page.values()),
    }