"""Reranking strategies for refining retrieved candidates in RAGBench."""

import re
from abc import ABC, abstractmethod
from typing import Any

from ragbench.models import RetrievalResult
from ragbench.text import fold_case


def _select(results: list[RetrievalResult], top_k: int | None) -> list[RetrievalResult]:
    """Return the first ``top_k`` results, or all of them when ``top_k`` is ``None``.

    A ``top_k`` of zero or less selects nothing, like the retrievers; a plain slice
    would count a negative value from the end and keep most candidates.
    """
    if top_k is None:
        return list(results)
    return results[:top_k] if top_k > 0 else []


class BaseReranker(ABC):
    """Abstract base class for candidate reranking."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Rerank retrieval results for a given query."""
        pass


class NoOpReranker(BaseReranker):
    """Pass-through reranker preserving original order and scores."""

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not results:
            return []
        selected = _select(results, top_k)
        return [
            RetrievalResult(chunk=r.chunk, score=r.score, rank=idx)
            for idx, r in enumerate(selected, start=1)
        ]


class LexicalReranker(BaseReranker):
    """Zero-dependency lexical reranker scoring query term frequency in candidate chunks."""

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not results:
            return []

        q_tokens = re.findall(r"\w+", fold_case(query))
        if not q_tokens:
            return NoOpReranker().rerank(query, results, top_k)

        scored: list[RetrievalResult] = []
        for r in results:
            text_tokens = re.findall(r"\w+", fold_case(r.chunk.text))
            overlap_score = sum(text_tokens.count(tok) for tok in q_tokens)
            norm_score = overlap_score / max(len(text_tokens), 1)
            scored.append(RetrievalResult(chunk=r.chunk, score=norm_score, rank=0))

        scored.sort(key=lambda x: x.score, reverse=True)
        selected = _select(scored, top_k)
        for idx, item in enumerate(selected, start=1):
            item.rank = idx
        return selected


class CrossEncoderReranker(BaseReranker):
    """Reranker using sentence-transformers CrossEncoder with automatic lexical fallback."""

    def __init__(
        self,
        model_name: str | None = None,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self._model = model
        self._fallback = LexicalReranker()
        #: Why the lexical fallback is in use instead of a cross-encoder, or ``None``.
        self.fallback_reason: str | None = None

        if self._model is None:
            if self.model_name is None:
                self.fallback_reason = "no cross-encoder model name was given"
            else:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name)
                except Exception as exc:
                    self._model = None
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not results:
            return []

        if self._model is not None:
            pairs = [[query, r.chunk.text] for r in results]
            raw_scores = self._model.predict(pairs)
            scored: list[RetrievalResult] = []
            for r, s in zip(results, raw_scores, strict=True):
                scored.append(RetrievalResult(chunk=r.chunk, score=float(s), rank=0))
            scored.sort(key=lambda x: x.score, reverse=True)
            selected = _select(scored, top_k)
            for idx, item in enumerate(selected, start=1):
                item.rank = idx
            return selected

        return self._fallback.rerank(query=query, results=results, top_k=top_k)


def get_reranker(
    name: str | None = None,
    model_name: str | None = None,
) -> BaseReranker:
    """Factory function for retrieving reranker instances."""
    if not name or name.strip().lower() in ["none", "noop"]:
        return NoOpReranker()

    clean_name = name.strip().lower()
    if clean_name in ["lexical", "overlap"]:
        return LexicalReranker()
    elif clean_name in ["cross-encoder", "cross_encoder", "ce"]:
        return CrossEncoderReranker(model_name=model_name)
    else:
        raise ValueError(
            f"Unknown reranking strategy '{name}'. Supported: 'none', 'lexical', 'cross-encoder'"
        )
