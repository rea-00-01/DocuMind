from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

@lru_cache(maxsize=2)
def _model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)

def embed_documents(texts: list[str], model_name: str) -> np.ndarray:
    """BGE passages use no instruction prefix; return normalized float32 vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    return _model(model_name).encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=len(texts) > 8).astype(np.float32)

def embed_query(text: str, model_name: str) -> np.ndarray:
    """BGE search queries use the retrieval instruction prefix."""
    vector = _model(model_name).encode([QUERY_PREFIX + text], normalize_embeddings=True,
                                       convert_to_numpy=True)
    return vector.astype(np.float32)