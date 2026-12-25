"""Command line interface and terminal reporting for RAGBench."""

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from ragbench import __version__
from ragbench.benchmark import BenchmarkRunner
from ragbench.csv_report import render_csv
from ragbench.dataset import load_dataset_from_directory, load_dataset_from_json
from ragbench.html_report import render_html
from ragbench.models import BenchmarkConfig, BenchmarkReport


def format_ascii_table(report: BenchmarkReport) -> str:
    """Format benchmark report into a clean, human-readable ASCII table."""
    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f" RAGBench Evaluation Report: {report.dataset_name}")
    lines.append(f" Documents: {report.num_documents} | Queries: {report.num_queries}")
    lines.append("=" * 88)

    if not report.results:
        lines.append(" No benchmark results available.")
        lines.append("=" * 88)
        return "\n".join(lines)

    first_res = report.results[0]
    k_keys = sorted(first_res.metrics.recall_at_k.keys())
    k_headers = " | ".join([f"R@{k:<2}" for k in k_keys])

    ndcg_k = max(first_res.metrics.ndcg_at_k, default=None)
    ndcg_header = f" | {f'nDCG@{ndcg_k}':<7}" if ndcg_k is not None else ""

    has_reranker = any(
        res.reranking_strategy
        and res.reranking_strategy.lower() not in ["none", "noop", ""]
        for res in report.results
    )

    ret_width = max(
        12, max((len(r.retrieval_strategy) for r in report.results), default=12)
    )

    if has_reranker:
        header = f"{'Chunking':<10} | {'Retrieval':<{ret_width}} | {'Reranker':<10} | {'Chunks':<6} | {k_headers} | {'MRR':<6}{ndcg_header} | {'Lat(ms)':<7}"
    else:
        header = f"{'Chunking':<12} | {'Retrieval':<{ret_width}} | {'Chunks':<6} | {k_headers} | {'MRR':<6}{ndcg_header} | {'Lat(ms)':<7}"
    lines.append(header)
    lines.append("-" * len(header))

    for res in report.results:
        n_chunks = str(res.num_chunks)
        recalls_str = " | ".join(
            [f"{res.metrics.recall_at_k.get(k, 0.0):.3f}" for k in k_keys]
        )
        mrr_str = f"{res.metrics.mrr:.3f}"
        ndcg_str = (
            f" | {res.metrics.ndcg_at_k.get(ndcg_k, 0.0):<7.3f}"
            if ndcg_k is not None
            else ""
        )
        lat_str = f"{res.metrics.avg_latency_ms:.2f}"

        if has_reranker:
            chunk_name = res.chunking_strategy[:10]
            ret_name = res.retrieval_strategy[:ret_width]
            rerank_name = (res.reranking_strategy or "none")[:10]
            row = f"{chunk_name:<10} | {ret_name:<{ret_width}} | {rerank_name:<10} | {n_chunks:<6} | {recalls_str} | {mrr_str:<6}{ndcg_str} | {lat_str:<7}"
        else:
            chunk_name = res.chunking_strategy[:12]
            ret_name = res.retrieval_strategy[:ret_width]
            row = f"{chunk_name:<12} | {ret_name:<{ret_width}} | {n_chunks:<6} | {recalls_str} | {mrr_str:<6}{ndcg_str} | {lat_str:<7}"
        lines.append(row)

    lines.append("=" * 88)
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be zero or greater, got {value}")
    return number


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="RAGBench: Benchmark chunking and retrieval strategies on RAG datasets.",
    )
    parser.add_argument(
        "--version", "-v", action="version", version=f"ragbench {__version__}"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=None,
        help="Path to JSON dataset file (or use --docs-dir with --queries)",
    )
    parser.add_argument(
        "--docs-dir",
        type=str,
        default=None,
        help="Directory of .txt/.md documents (file name without extension is the "
        "document ID); requires --queries",
    )
    parser.add_argument(
        "--queries",
        type=str,
        default=None,
        help="Path to the queries JSON file that goes with --docs-dir",
    )
    parser.add_argument(
        "--chunkers",
        "-c",
        nargs="+",
        default=["fixed", "recursive"],
        help="Chunking strategies to evaluate (fixed, recursive, sentence)",
    )
    parser.add_argument(
        "--retrievers",
        "-r",
        nargs="+",
        default=["bm25", "vector"],
        help="Retrieval strategies to evaluate (e.g. bm25 vector tfidf hybrid)",
    )
    parser.add_argument(
        "--k-values",
        "-k",
        nargs="+",
        type=_positive_int,
        default=[1, 3, 5, 10],
        help="K thresholds for Recall@K and Precision@K",
    )
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=500,
        help="Target chunk size in characters (default: 500)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=_non_negative_int,
        default=50,
        help="Chunk overlap in characters (default: 50)",
    )
    parser.add_argument(
        "--vector-model",
        type=str,
        default=None,
        help="sentence-transformers model name for dense vector search",
    )
    parser.add_argument(
        "--vector-models",
        nargs="+",
        default=None,
        help="List of sentence-transformers model names to compare across vector retrieval",
    )
    parser.add_argument(
        "--rrf-k",
        type=_positive_int,
        default=60,
        help="RRF constant k for hybrid retrieval (default: 60)",
    )
    parser.add_argument(
        "--reranker",
        type=str,
        default=None,
        help="Optional reranking strategy: 'none', 'lexical', 'cross-encoder'",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Model name for cross-encoder reranker",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to save report (JSON format)",
    )
    parser.add_argument(
        "--html",
        type=str,
        default=None,
        help="Path to save a self-contained HTML comparison report",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to save a flat CSV table (one row per strategy combination)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON to stdout instead of ASCII table",
    )

    parsed = parser.parse_args(args)
    if parsed.dataset and (parsed.docs_dir or parsed.queries):
        parser.error("--dataset cannot be combined with --docs-dir or --queries")
    if not parsed.dataset and not (parsed.docs_dir and parsed.queries):
        parser.error("give --dataset, or both --docs-dir and --queries")
    return parsed


def _output_path_problem(path: Path) -> str | None:
    """Why ``path`` cannot be written, or ``None``; missing parents are fine."""
    if path.is_dir():
        return "it is a directory"
    for parent in path.parents:
        if parent.exists():
            return None if parent.is_dir() else f"{parent} is not a directory"
    return None


def _same_file(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    return first.absolute().resolve() == second.absolute().resolve()


def _output_clash(parsed: argparse.Namespace) -> str | None:
    """Name two paths that are one file, where writing would destroy the first.

    Checks each report against the dataset and each report against the ones
    before it (``--output``, ``--html``, ``--csv``).
    """
    source_label = "dataset" if parsed.dataset else "queries file"
    source = parsed.dataset or parsed.queries
    pairs = (
        ("report", parsed.output, source_label, source),
        ("HTML report", parsed.html, source_label, source),
        ("CSV report", parsed.csv, source_label, source),
        ("HTML report", parsed.html, "report", parsed.output),
        ("CSV report", parsed.csv, "report", parsed.output),
        ("CSV report", parsed.csv, "HTML report", parsed.html),
    )
    for label, path, other_label, other in pairs:
        if path and other and _same_file(Path(path), Path(other)):
            return f"{label} path {path} is the same file as the {other_label}"
    return None


def main(args: list[str] | None = None) -> int:
    parsed = parse_args(args)

    # Fail before a long benchmark, not after it.
    for label, path in (
        ("report", parsed.output),
        ("HTML report", parsed.html),
        ("CSV report", parsed.csv),
    ):
        problem = _output_path_problem(Path(path)) if path else None
        if problem:
            print(f"Error: cannot write {label} to {path}: {problem}", file=sys.stderr)
            return 1

    clash = _output_clash(parsed)
    if clash:
        print(f"Error: {clash}", file=sys.stderr)
        return 1

    if parsed.dataset:
        dataset_path = Path(parsed.dataset)
        if not dataset_path.exists():
            print(
                f"Error: Dataset file not found at '{parsed.dataset}'", file=sys.stderr
            )
            return 1

    try:
        dataset = (
            load_dataset_from_json(parsed.dataset)
            if parsed.dataset
            else load_dataset_from_directory(
                parsed.docs_dir, parsed.queries, dataset_name=Path(parsed.docs_dir).name
            )
        )
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        return 1

    try:
        config = BenchmarkConfig(
            chunking_strategies=parsed.chunkers,
            retrieval_strategies=parsed.retrievers,
            k_values=parsed.k_values,
            chunk_size=parsed.chunk_size,
            chunk_overlap=parsed.chunk_overlap,
            vector_model_name=parsed.vector_model,
            vector_model_names=parsed.vector_models,
            rrf_k=parsed.rrf_k,
            reranking_strategy=parsed.reranker,
            reranker_model_name=parsed.reranker_model,
        )
        report = BenchmarkRunner(config=config).run(dataset=dataset)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for result in report.results:
        if result.reranker_fallback:
            print(
                f"Warning: the cross-encoder reranker could not be used "
                f"({result.reranker_fallback}); results use the lexical "
                "reranker instead.",
                file=sys.stderr,
            )
        if result.embedding_fallback:
            print(
                f"Warning: embedding model '{result.embedding_model}' could not be "
                f"loaded ({result.embedding_fallback}); '{result.retrieval_strategy}' "
                "results use the TF-IDF fallback instead.",
                file=sys.stderr,
            )

    if parsed.json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_ascii_table(report))

    outputs: tuple[tuple[str, str | None, Callable[[], str]], ...] = (
        ("report", parsed.output, lambda: report.model_dump_json(indent=2)),
        ("HTML report", parsed.html, lambda: render_html(report)),
        ("CSV report", parsed.csv, lambda: render_csv(report)),
    )
    for label, path, content in outputs:
        if not path:
            continue
        out_path = Path(path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content(), encoding="utf-8")
        except OSError as e:
            print(f"Error: cannot write {label} to {out_path}: {e}", file=sys.stderr)
            return 1
        print(f"{label[0].upper()}{label[1:]} saved to {out_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
