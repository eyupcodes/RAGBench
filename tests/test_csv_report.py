"""Tests for the CSV report."""

import csv
import io

from ragbench.csv_report import render_csv
from ragbench.models import BenchmarkReport, EvaluationMetrics, StrategyResult


def _result(chunking="fixed", retrieval="bm25", **extra):
    metrics = extra.pop(
        "metrics",
        EvaluationMetrics(
            recall_at_k={1: 0.5, 3: 1.0},
            precision_at_k={1: 0.5, 3: 0.4},
            ndcg_at_k={1: 0.5, 3: 0.75},
            hit_at_k={1: 0.5, 3: 1.0},
            mrr=0.7,
            avg_latency_ms=1.25,
        ),
    )
    return StrategyResult(
        chunking_strategy=chunking,
        retrieval_strategy=retrieval,
        num_chunks=7,
        metrics=metrics,
        **extra,
    )


def _rows(*results):
    report = BenchmarkReport(
        dataset_name="demo", num_documents=3, num_queries=2, results=list(results)
    )
    return list(csv.DictReader(io.StringIO(render_csv(report))))


def test_one_row_per_strategy_with_a_column_per_metric_and_k():
    rows = _rows(_result("fixed", "bm25"), _result("recursive", "tfidf"))

    assert [(r["chunking"], r["retrieval"]) for r in rows] == [
        ("fixed", "bm25"),
        ("recursive", "tfidf"),
    ]
    first = rows[0]
    assert first["num_chunks"] == "7"
    assert first["recall@1"] == "0.5" and first["recall@3"] == "1.0"
    assert first["precision@3"] == "0.4" and first["ndcg@3"] == "0.75"
    assert first["hit@1"] == "0.5"
    assert first["mrr"] == "0.7" and first["avg_latency_ms"] == "1.25"
    assert first["answer_score"] == ""


def test_an_empty_report_still_has_a_header_row():
    text = render_csv(BenchmarkReport(dataset_name="d", num_documents=1, num_queries=1))

    assert text == (
        "chunking,retrieval,reranking,embedding_model,num_chunks,"
        "mrr,avg_latency_ms,answer_score\n"
    )


def test_columns_are_grouped_by_metric_and_sorted_by_k():
    header = next(csv.reader(io.StringIO(render_csv(_report_with(_result())))))
    assert header == [
        "chunking",
        "retrieval",
        "reranking",
        "embedding_model",
        "num_chunks",
        "recall@1",
        "recall@3",
        "precision@1",
        "precision@3",
        "ndcg@1",
        "ndcg@3",
        "hit@1",
        "hit@3",
        "mrr",
        "avg_latency_ms",
        "answer_score",
    ]


def _report_with(*results):
    return BenchmarkReport(
        dataset_name="demo", num_documents=3, num_queries=2, results=list(results)
    )


def test_optional_fields_are_filled_when_present():
    metrics = EvaluationMetrics(recall_at_k={1: 1.0}, answer_score=0.8)
    rows = _rows(
        _result(
            retrieval="vector",
            reranking_strategy="lexical",
            embedding_model="m/e5",
            metrics=metrics,
        )
    )

    assert rows[0]["reranking"] == "lexical"
    assert rows[0]["embedding_model"] == "m/e5"
    assert rows[0]["answer_score"] == "0.8"


def test_a_k_missing_from_one_result_leaves_an_empty_cell():
    wide = EvaluationMetrics(recall_at_k={1: 1.0, 5: 1.0})
    narrow = EvaluationMetrics(recall_at_k={1: 0.0})

    rows = _rows(_result(metrics=wide), _result(metrics=narrow))

    assert rows[0]["recall@5"] == "1.0"
    assert rows[1]["recall@5"] == ""


def test_text_cells_cannot_run_as_spreadsheet_formulas():
    rows = _rows(_result("=cmd()", "+x", reranking_strategy="@y", embedding_model="-z"))

    assert rows[0]["chunking"] == "'=cmd()"
    assert rows[0]["retrieval"] == "'+x"
    assert rows[0]["reranking"] == "'@y"
    assert rows[0]["embedding_model"] == "'-z"
