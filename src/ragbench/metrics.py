"""Evaluation metrics and answer evaluation hooks for RAGBench."""

import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter

from ragbench.models import EvaluationMetrics, Query, RetrievalResult


def _normalize_answer(text: str) -> str:
    """NFKC-normalize and case-fold so equivalent Unicode spellings compare equal."""
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _get_relevant_doc_ids(query: Query) -> set[str]:
    """Extract ground truth document IDs for a query."""
    return set(query.relevant_doc_ids)


def calculate_recall_at_k(
    results: list[RetrievalResult], relevant_ids: set[str], k: int
) -> float:
    """
    Calculate Recall@K: proportion of relevant documents retrieved in top-k results.
    """
    if k <= 0 or not relevant_ids:
        return 0.0

    top_k_results = results[:k]
    retrieved_doc_ids = {r.chunk.doc_id for r in top_k_results}
    hits = len(retrieved_doc_ids.intersection(relevant_ids))
    return hits / len(relevant_ids)


def calculate_precision_at_k(
    results: list[RetrievalResult], relevant_ids: set[str], k: int
) -> float:
    """Calculate Precision@K: proportion of top-k retrieved documents that are relevant.

    Several chunks can come from one document, so each document is counted once.
    """
    if k <= 0:
        return 0.0

    retrieved_doc_ids = {r.chunk.doc_id for r in results[:k]}
    if not retrieved_doc_ids:
        return 0.0

    hits = len(retrieved_doc_ids.intersection(relevant_ids))
    return hits / len(retrieved_doc_ids)


def calculate_hit_at_k(
    results: list[RetrievalResult], relevant_ids: set[str], k: int
) -> float:
    """Calculate Hit@K: 1.0 if any relevant document appears in the top-k, else 0.0."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return 1.0 if any(r.chunk.doc_id in relevant_ids for r in results[:k]) else 0.0


def calculate_ndcg_at_k(
    results: list[RetrievalResult], relevant_ids: set[str], k: int
) -> float:
    """Calculate nDCG@K with binary relevance.

    Several chunks can come from one document, so a relevant document earns its gain
    once, at the rank of its best-ranked chunk. The ideal ranking places
    ``min(len(relevant_ids), k)`` relevant documents first.
    """
    if k <= 0 or not relevant_ids:
        return 0.0

    seen: set[str] = set()
    dcg = 0.0
    for position, res in enumerate(results[:k], start=1):
        doc_id = res.chunk.doc_id
        if doc_id in relevant_ids and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(position + 1)

    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant_ids), k) + 1))
    return dcg / ideal


def calculate_mrr(results: list[RetrievalResult], relevant_ids: set[str]) -> float:
    """Calculate Mean Reciprocal Rank (MRR) for a single query."""
    if not relevant_ids or not results:
        return 0.0

    for rank, res in enumerate(results, start=1):
        if res.chunk.doc_id in relevant_ids:
            return 1.0 / rank

    return 0.0


class BaseAnswerEvaluator(ABC):
    """Abstract base class for answer evaluation hooks."""

    @abstractmethod
    def evaluate(self, generated_answer: str, ground_truth: str) -> float:
        """Evaluate generated answer against ground truth. Returns score between 0.0 and 1.0."""
        pass


class ExactMatchAnswerEvaluator(BaseAnswerEvaluator):
    """Binary exact match answer evaluator (case-insensitive, trimmed)."""

    def evaluate(self, generated_answer: str, ground_truth: str) -> float:
        return (
            1.0
            if _normalize_answer(generated_answer) == _normalize_answer(ground_truth)
            else 0.0
        )


class TokenOverlapAnswerEvaluator(BaseAnswerEvaluator):
    """Token-level F1 overlap evaluator (deterministic, no external LLM required)."""

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", _normalize_answer(text))

    def evaluate(self, generated_answer: str, ground_truth: str) -> float:
        gen_tokens = self._tokenize(generated_answer)
        gt_tokens = self._tokenize(ground_truth)

        if not gen_tokens or not gt_tokens:
            return 1.0 if gen_tokens == gt_tokens else 0.0

        gen_counter = Counter(gen_tokens)
        gt_counter = Counter(gt_tokens)

        overlap = sum((gen_counter & gt_counter).values())
        if overlap == 0:
            return 0.0

        precision = overlap / len(gen_tokens)
        recall = overlap / len(gt_tokens)
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1


def evaluate_retrieval_batch(
    query_results: list[list[RetrievalResult]],
    queries: list[Query],
    k_values: list[int] | None = None,
    latencies_ms: list[float] | None = None,
    answer_evaluator: BaseAnswerEvaluator | None = None,
    generated_answers: list[str] | None = None,
) -> EvaluationMetrics:
    """Calculate aggregate benchmark metrics across all queries.

    Repeated entries in ``k_values`` are counted once.

    Raises ``ValueError`` if ``k_values`` has a non-positive entry, or if
    ``query_results``, ``latencies_ms`` or ``generated_answers`` (when given) do
    not have one entry per query, since a mismatch would silently drop queries
    from the averages or the answer score.
    """
    if len(query_results) != len(queries):
        raise ValueError(
            f"query_results has {len(query_results)} entries "
            f"but there are {len(queries)} queries"
        )
    for name, values in (
        ("latencies_ms", latencies_ms),
        ("generated_answers", generated_answers),
    ):
        if values is not None and len(values) != len(queries):
            raise ValueError(
                f"{name} has {len(values)} entries but there are {len(queries)} queries"
            )
    if k_values is None:
        k_values = [1, 3, 5, 10]
    if any(k < 1 for k in k_values):
        raise ValueError(f"k_values must be positive integers, got {k_values}")
    # A repeated k would be summed once per occurrence but averaged per query.
    k_values = list(dict.fromkeys(k_values))
    if not queries:
        return EvaluationMetrics()

    n_queries = len(queries)
    recall_sums: dict[int, float] = {k: 0.0 for k in k_values}
    precision_sums: dict[int, float] = {k: 0.0 for k in k_values}
    ndcg_sums: dict[int, float] = {k: 0.0 for k in k_values}
    hit_sums: dict[int, float] = {k: 0.0 for k in k_values}
    mrr_sum = 0.0

    for query, results in zip(queries, query_results, strict=True):
        rel_ids = _get_relevant_doc_ids(query)
        for k in k_values:
            recall_sums[k] += calculate_recall_at_k(results, rel_ids, k)
            precision_sums[k] += calculate_precision_at_k(results, rel_ids, k)
            ndcg_sums[k] += calculate_ndcg_at_k(results, rel_ids, k)
            hit_sums[k] += calculate_hit_at_k(results, rel_ids, k)
        mrr_sum += calculate_mrr(results, rel_ids)

    mean_recall = {k: round(val / n_queries, 4) for k, val in recall_sums.items()}
    mean_precision = {k: round(val / n_queries, 4) for k, val in precision_sums.items()}
    mean_ndcg = {k: round(val / n_queries, 4) for k, val in ndcg_sums.items()}
    mean_hit = {k: round(val / n_queries, 4) for k, val in hit_sums.items()}
    mean_mrr = round(mrr_sum / n_queries, 4)
    avg_latency = (
        round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
    )

    answer_score = None
    if answer_evaluator and generated_answers:
        scores = []
        for q, gen_ans in zip(queries, generated_answers, strict=True):
            if q.ground_truth_answer is not None:
                score = answer_evaluator.evaluate(gen_ans, q.ground_truth_answer)
                scores.append(score)
        if scores:
            answer_score = round(sum(scores) / len(scores), 4)

    return EvaluationMetrics(
        recall_at_k=mean_recall,
        precision_at_k=mean_precision,
        ndcg_at_k=mean_ndcg,
        hit_at_k=mean_hit,
        mrr=mean_mrr,
        avg_latency_ms=avg_latency,
        answer_score=answer_score,
    )
