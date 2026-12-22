"""Render a benchmark report as CSV, one row per strategy combination.

The metric dictionaries of the JSON report (``recall_at_k`` and friends, keyed by
k) become one column each, so the file loads straight into a spreadsheet or
pandas. Text cells that a spreadsheet would run as a formula get a leading
single quote, because strategy and model names come from the command line.
"""

import csv
import io

from ragbench.models import BenchmarkReport

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_FIXED_COLUMNS = ("chunking", "retrieval", "reranking", "embedding_model", "num_chunks")


def _text(value: str | None) -> str:
    """Return ``value`` as a cell, neutralising a leading formula character."""
    if value is None:
        return ""
    return "'" + value if value.startswith(_FORMULA_PREFIXES) else value


def render_csv(report: BenchmarkReport) -> str:
    """Return the report as CSV text with a header row (empty report: header only)."""
    ks: dict[str, list[int]] = {
        name: sorted({k for r in report.results for k in getattr(r.metrics, attr)})
        for name, attr in (
            ("recall", "recall_at_k"),
            ("precision", "precision_at_k"),
            ("ndcg", "ndcg_at_k"),
            ("hit", "hit_at_k"),
        )
    }
    header = [
        *_FIXED_COLUMNS,
        *(f"{name}@{k}" for name, values in ks.items() for k in values),
        "mrr",
        "avg_latency_ms",
        "answer_score",
    ]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    for result in report.results:
        metrics = result.metrics
        by_name = {
            "recall": metrics.recall_at_k,
            "precision": metrics.precision_at_k,
            "ndcg": metrics.ndcg_at_k,
            "hit": metrics.hit_at_k,
        }
        writer.writerow(
            [
                _text(result.chunking_strategy),
                _text(result.retrieval_strategy),
                _text(result.reranking_strategy),
                _text(result.embedding_model),
                result.num_chunks,
                *(
                    by_name[name].get(k, "")
                    for name, values in ks.items()
                    for k in values
                ),
                metrics.mrr,
                metrics.avg_latency_ms,
                "" if metrics.answer_score is None else metrics.answer_score,
            ]
        )
    return stream.getvalue()
