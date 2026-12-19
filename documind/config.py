from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "30"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))
    pdf_dir: Path = Path(os.getenv("PDF_DIR", "data/pdfs"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/index"))

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than zero")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be nonnegative and smaller than CHUNK_SIZE")
        if self.top_k <= 0 or self.max_context_chars <= 0 or self.rerank_candidates <= 0:
            raise ValueError("TOP_K, MAX_CONTEXT_CHARS, and RERANK_CANDIDATES must be greater than zero")

settings = Settings()
settings.validate()
