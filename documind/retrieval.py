import json
from functools import lru_cache
from pathlib import Path
import re
import math
import faiss
import numpy as np
from sentence_transformers import CrossEncoder
from documind.embeddings import embed_documents, embed_query

@lru_cache(maxsize=2)
def _load_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, max_length=512)

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def _bm25_scores(query: str, chunks: list[dict]) -> list[float]:
    """Small dependency-free BM25 search over the current chunk collection."""
    documents = [_tokens(chunk["text"]) for chunk in chunks]
    query_terms = set(_tokens(query))
    if not documents or not query_terms:
        return [0.0] * len(documents)
    lengths = [len(doc) for doc in documents]
    average_length = sum(lengths) / len(lengths)
    if average_length == 0:
        return [0.0] * len(documents)
    term_sets = [set(doc) for doc in documents]
    doc_frequency = {
        term: sum(1 for terms in term_sets if term in terms)
        for term in query_terms
    }
    k1, b = 1.5, 0.75
    scores = []
    for doc, length in zip(documents, lengths):
        frequencies = {}
        for token in doc:
            if token in query_terms:
                frequencies[token] = frequencies.get(token, 0) + 1
        score = 0.0
        for term, frequency in frequencies.items():
            df = doc_frequency[term]
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += idf * frequency * (k1 + 1) / denominator
        scores.append(score)
    return scores

class VectorIndex:
    """Exact cosine-style retrieval via normalized vectors and FAISS inner product."""
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.index = None
        self.chunks: list[dict] = []
        self.reranker = None

    def build(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("No text chunks to index")
        vectors = embed_documents([c["text"] for c in chunks], self.model_name)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunks = chunks

    def search(self, query: str, top_k: int, reranker_model: str = "BAAI/bge-reranker-base",
               candidate_count: int = 30) -> list[dict]:
        if self.index is None:
            raise RuntimeError("Index has not been built or loaded")
        candidate_count = min(max(top_k, candidate_count), len(self.chunks))
        dense_scores, ids = self.index.search(
            embed_query(query, self.model_name), candidate_count
        )
        dense_ranked = [
            (int(i), float(score)) for score, i in zip(dense_scores[0], ids[0]) if i >= 0
        ]
        lexical_scores = _bm25_scores(query, self.chunks)
        lexical_ranked = sorted(
            enumerate(lexical_scores), key=lambda item: item[1], reverse=True
        )
        # Union vector and lexical candidates so the cross-encoder sees either kind of match.
        candidate_ids = []
        seen = set()
        for ranked in (dense_ranked[:candidate_count], lexical_ranked[:candidate_count]):
            for index, _score in ranked:
                if index not in seen:
                    candidate_ids.append(index)
                    seen.add(index)
        dense_score_by_id = dict(dense_ranked)
        candidates = [
            (index, dense_score_by_id.get(index, 0.0))
            for index in candidate_ids
        ]
        if self.reranker is None:
            self.reranker = _load_reranker(reranker_model)
        pairs = [(query, self.chunks[i]["text"]) for i, _ in candidates]
        rerank_scores = self.reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(candidates, rerank_scores), key=lambda item: float(item[1]), reverse=True
        )[:top_k]
        return [
            {**self.chunks[index], "score": float(rerank_score),
             "rerank_score": float(rerank_score), "dense_score": dense_score}
            for ((index, dense_score), rerank_score) in ranked
        ]

    def save(self, directory: Path) -> None:
        if self.index is None:
            raise RuntimeError("Nothing to save")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "vectors.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps({"model": self.model_name, "chunks": self.chunks}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_model: str) -> "VectorIndex":
        metadata = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        if metadata["model"] != expected_model:
            raise ValueError(f"Index uses {metadata['model']}; configured model is {expected_model}. Rebuild the index.")
        result = cls(expected_model)
        result.index = faiss.read_index(str(directory / "vectors.faiss"))
        result.chunks = metadata["chunks"]
        if result.index.ntotal != len(result.chunks):
            raise ValueError("Index and chunk metadata counts do not match")
        return result
