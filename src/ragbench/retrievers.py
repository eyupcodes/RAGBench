"""Retrieval strategies for RAGBench (BM25, TF-IDF Vector fallback, and Embedding Vector)."""

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

from ragbench.models import Chunk, RetrievalResult
from ragbench.text import fold_case


class BaseRetriever(ABC):
    """Abstract base class for all retrieval strategies."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._index()

    @abstractmethod
    def _index(self) -> None:
        """Build the retrieval index from the provided chunks."""
        pass

    @abstractmethod
    def _search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        """Search the index and return (Chunk, score) tuples."""
        pass

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve top_k most relevant chunks for a given query."""
        if not self.chunks or top_k <= 0 or not query.strip():
            return []

        raw_results = self._search(query=query, top_k=top_k)
        results: list[RetrievalResult] = []
        for rank, (chunk, score) in enumerate(raw_results, start=1):
            results.append(RetrievalResult(chunk=chunk, score=float(score), rank=rank))
        return results


def _tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer on case-folded text."""
    return re.findall(r"\b\w+\b", fold_case(text))


class PurePythonBM25:
    """Zero-dependency BM25 implementation (Okapi BM25) for deterministic fallback."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (
            sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 1.0
        )
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self._calc_idf(corpus)

    def _calc_idf(self, corpus: list[list[str]]) -> None:
        df: dict[str, int] = Counter()
        for doc in corpus:
            frequencies = Counter(doc)
            self.doc_freqs.append(frequencies)
            for word in frequencies.keys():
                df[word] += 1

        for word, freq in df.items():
            # Standard Lucene/Okapi smoothed IDF
            self.idf[word] = math.log(
                1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5)
            )

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        for token in query_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]
            for i, doc_freq in enumerate(self.doc_freqs):
                if token in doc_freq:
                    tf = doc_freq[token]
                    doc_len = self.doc_lens[i]
                    numerator = tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (
                        1.0 - self.b + self.b * (doc_len / self.avgdl)
                    )
                    scores[i] += idf_val * (numerator / denominator)
        return scores


class BM25Retriever(BaseRetriever):
    """BM25 keyword search retriever."""

    def _index(self) -> None:
        self.tokenized_corpus = [_tokenize(chunk.text) for chunk in self.chunks]
        if not self.tokenized_corpus:
            self._bm25 = None
            self._is_rank_bm25 = False
            return

        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self.tokenized_corpus)
            self._is_rank_bm25 = True
        except ImportError:
            self._bm25 = PurePythonBM25(self.tokenized_corpus)
            self._is_rank_bm25 = False

    def _search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        return [(self.chunks[i], scores[i]) for i in ranked_indices if scores[i] > 0.0]


class TFIDFVectorRetriever(BaseRetriever):
    """Deterministic TF-IDF cosine-similarity vector retriever (zero external dependency)."""

    def _index(self) -> None:
        self.doc_tokens = [_tokenize(c.text) for c in self.chunks]
        self.n_docs = len(self.chunks)
        df: dict[str, int] = Counter()
        for doc in self.doc_tokens:
            unique_words = set(doc)
            for w in unique_words:
                df[w] += 1

        self.idf: dict[str, float] = {
            w: math.log((1.0 + self.n_docs) / (1.0 + freq)) + 1.0
            for w, freq in df.items()
        }

        self.doc_vectors: list[dict[str, float]] = []
        self.doc_norms: list[float] = []

        for doc in self.doc_tokens:
            tf = Counter(doc)
            vec: dict[str, float] = {}
            for w, count in tf.items():
                if w in self.idf:
                    vec[w] = (count / len(doc)) * self.idf[w] if doc else 0.0
            norm = math.sqrt(sum(v * v for v in vec.values()))
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm if norm > 0.0 else 1.0)

    def _search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        q_vec: dict[str, float] = {}
        for w, count in q_tf.items():
            if w in self.idf:
                q_vec[w] = (count / len(q_tokens)) * self.idf[w]
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return []

        scores: list[float] = []
        for i, d_vec in enumerate(self.doc_vectors):
            dot_product = sum(q_val * d_vec.get(w, 0.0) for w, q_val in q_vec.items())
            sim = dot_product / (q_norm * self.doc_norms[i])
            scores.append(sim)

        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        return [(self.chunks[i], scores[i]) for i in ranked_indices if scores[i] > 0.0]


class VectorRetriever(BaseRetriever):
    """
    Dense vector retriever using sentence-transformers when available,
    otherwise falling back automatically to TFIDFVectorRetriever.
    """

    def __init__(self, chunks: list[Chunk], model_name: str | None = None):
        self.model_name = model_name
        self._dense_model: Any = None
        self._dense_embeddings: Any = None
        self._fallback_retriever: TFIDFVectorRetriever | None = None
        # Why the requested embedding model was not used (None when it was, or
        # when no model was requested and TF-IDF is the intended behaviour).
        self.fallback_reason: str | None = None
        super().__init__(chunks)

    def _index(self) -> None:
        if not self.chunks:
            return

        if self.model_name is not None:
            try:
                from sentence_transformers import SentenceTransformer

                self._dense_model = SentenceTransformer(self.model_name)
                texts = [c.text for c in self.chunks]
                self._dense_embeddings = self._dense_model.encode(
                    texts, normalize_embeddings=True
                )
                return
            except Exception as exc:
                self.fallback_reason = f"{type(exc).__name__}: {exc}"

        self._fallback_retriever = TFIDFVectorRetriever(self.chunks)

    def _search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._dense_model is not None and self._dense_embeddings is not None:
            import numpy as np

            q_emb = self._dense_model.encode([query], normalize_embeddings=True)[0]
            scores = np.dot(self._dense_embeddings, q_emb)
            ranked = np.argsort(-scores)[:top_k]
            return [(self.chunks[i], float(scores[i])) for i in ranked]

        if self._fallback_retriever is not None:
            return self._fallback_retriever._search(query, top_k)

        return []


class HybridRetriever(BaseRetriever):
    """Hybrid RRF retriever combining BM25 and TF-IDF, breaking ties by chunk ID."""

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.rrf_k = rrf_k
        super().__init__(chunks)

    def _index(self) -> None:
        self._bm25 = BM25Retriever(self.chunks)
        self._tfidf = TFIDFVectorRetriever(self.chunks)

    def _search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        pool_k = max(top_k * 3, 20)
        bm25_results = self._bm25._search(query, pool_k)
        tfidf_results = self._tfidf._search(query, pool_k)

        def rank_map(results: list[tuple[Chunk, float]]) -> dict[str, int]:
            return {chunk.id: rank for rank, (chunk, _) in enumerate(results, start=1)}

        bm25_ranks = rank_map(bm25_results)
        tfidf_ranks = rank_map(tfidf_results)
        chunk_by_id = {c.id: c for c in self.chunks}
        all_ids = set(bm25_ranks.keys()) | set(tfidf_ranks.keys())
        scored = []
        for cid in all_ids:
            rrf_score = 0.0
            if cid in bm25_ranks:
                rrf_score += 1.0 / (self.rrf_k + bm25_ranks[cid])
            if cid in tfidf_ranks:
                rrf_score += 1.0 / (self.rrf_k + tfidf_ranks[cid])
            scored.append((chunk_by_id[cid], rrf_score))
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:top_k]


def get_retriever(
    name: str,
    chunks: list[Chunk],
    vector_model_name: str | None = None,
    rrf_k: int = 60,
) -> BaseRetriever:
    """Factory function for instantiating retrievers."""
    clean_name = name.lower().strip()
    if clean_name == "bm25":
        return BM25Retriever(chunks=chunks)
    elif clean_name.startswith("vector:") or clean_name.startswith("dense:"):
        _, model_spec = name.strip().split(":", 1)
        target_model = model_spec.strip() or vector_model_name
        return VectorRetriever(chunks=chunks, model_name=target_model)
    elif clean_name in ["vector", "dense", "vector_search"]:
        return VectorRetriever(chunks=chunks, model_name=vector_model_name)
    elif clean_name in ["tfidf", "sparse_vector"]:
        return TFIDFVectorRetriever(chunks=chunks)
    elif clean_name in ["hybrid", "rrf", "hybrid_rrf"]:
        return HybridRetriever(chunks=chunks, rrf_k=rrf_k)
    else:
        raise ValueError(
            f"Unknown retrieval strategy '{name}'. Supported: 'bm25', 'vector', 'tfidf', 'hybrid'"
        )
