"""Tests for command-line interface and table reporting."""

import json
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from ragbench.cli import format_ascii_table, main, parse_args
from ragbench.models import (
    BenchmarkReport,
    EvaluationMetrics,
    StrategyResult,
)


@pytest.fixture
def sample_report():
    metrics = EvaluationMetrics(
        recall_at_k={1: 0.5, 3: 1.0, 5: 1.0},
        precision_at_k={1: 0.5, 3: 0.33, 5: 0.2},
        mrr=0.75,
        avg_latency_ms=15.42,
    )
    res1 = StrategyResult(
        chunking_strategy="fixed",
        retrieval_strategy="bm25",
        num_chunks=12,
        metrics=metrics,
    )
    res2 = StrategyResult(
        chunking_strategy="recursive",
        retrieval_strategy="vector",
        num_chunks=10,
        metrics=metrics,
    )
    return BenchmarkReport(
        dataset_name="cli_demo",
        num_documents=4,
        num_queries=2,
        results=[res1, res2],
    )


def test_format_ascii_table(sample_report):
    table_str = format_ascii_table(sample_report)
    assert "RAGBench Evaluation Report: cli_demo" in table_str
    assert "fixed" in table_str
    assert "recursive" in table_str
    assert "bm25" in table_str
    assert "0.750" in table_str


def test_format_ascii_table_shows_ndcg_when_available(sample_report):
    for res in sample_report.results:
        res.metrics.ndcg_at_k = {1: 0.5, 3: 0.8155, 5: 0.9}

    lines = format_ascii_table(sample_report).splitlines()
    header = next(line for line in lines if line.startswith("Chunking"))
    assert "nDCG@5" in header
    assert header.index("MRR") < header.index("nDCG@5") < header.index("Lat(ms)")
    assert "0.900" in next(line for line in lines if line.startswith("fixed"))


def test_format_ascii_table_omits_ndcg_without_data(sample_report):
    assert "nDCG" not in format_ascii_table(sample_report)


def test_format_ascii_table_empty():
    empty_report = BenchmarkReport(
        dataset_name="empty", num_documents=0, num_queries=0, results=[]
    )
    table_str = format_ascii_table(empty_report)
    assert "No benchmark results available." in table_str


def test_parse_args_defaults():
    args = parse_args(["--dataset", "data.json"])
    assert args.dataset == "data.json"
    assert args.chunkers == ["fixed", "recursive"]
    assert args.retrievers == ["bm25", "vector"]
    assert args.chunk_size == 500
    assert args.chunk_overlap == 50


def test_cli_main_success(tmp_path, capsys):
    dataset_content = {
        "name": "cli_test_ds",
        "documents": [
            {"id": "doc1", "text": "Python is a dynamic programming language."},
            {"id": "doc2", "text": "PostgreSQL is a relational database."},
        ],
        "queries": [
            {"id": "q1", "query": "Python language", "relevant_doc_ids": ["doc1"]},
        ],
    }
    ds_file = tmp_path / "ds.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")
    out_file = tmp_path / "report.json"

    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "tfidf",
            "--k-values",
            "1",
            "3",
            "--output",
            str(out_file),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "RAGBench Evaluation Report: cli_test_ds" in captured.out
    assert out_file.exists()


def test_cli_main_json_output(tmp_path, capsys):
    dataset_content = {
        "name": "json_test_ds",
        "documents": [{"id": "d1", "text": "Sample text"}],
        "queries": [{"id": "q1", "query": "Sample", "relevant_doc_ids": ["d1"]}],
    }
    ds_file = tmp_path / "ds_json.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")

    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "tfidf",
            "--json",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    parsed_json = json.loads(captured.out)
    assert parsed_json["dataset_name"] == "json_test_ds"
    assert len(parsed_json["results"]) == 1


def test_cli_hybrid_retriever(tmp_path, capsys):
    dataset_content = {
        "name": "hybrid_cli_ds",
        "documents": [{"id": "d1", "text": "Python programming language readability."}],
        "queries": [{"id": "q1", "query": "Python", "relevant_doc_ids": ["d1"]}],
    }
    ds_file = tmp_path / "hybrid_ds.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")
    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "hybrid",
            "--rrf-k",
            "30",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "hybrid" in captured.out.lower()


def test_format_ascii_table_with_reranker(sample_report):
    sample_report.results[0].reranking_strategy = "cross-encoder"
    table_str = format_ascii_table(sample_report)
    assert "Reranker" in table_str
    assert "cross-enco" in table_str


def test_cli_reranker_option(tmp_path, capsys):
    dataset_content = {
        "name": "rerank_cli_ds",
        "documents": [
            {"id": "d1", "text": "Machine learning and deep neural networks."}
        ],
        "queries": [
            {"id": "q1", "query": "neural networks", "relevant_doc_ids": ["d1"]}
        ],
    }
    ds_file = tmp_path / "rerank_ds.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")
    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "bm25",
            "--reranker",
            "lexical",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Reranker" in captured.out
    assert "lexical" in captured.out


def test_cli_multi_vector_models(tmp_path, capsys):
    dataset_content = {
        "name": "multi_vec_cli_ds",
        "documents": [{"id": "d1", "text": "Embeddings and vector search."}],
        "queries": [{"id": "q1", "query": "embeddings", "relevant_doc_ids": ["d1"]}],
    }
    ds_file = tmp_path / "vec_ds.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")
    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "vector",
            "--vector-models",
            "emb_alpha",
            "emb_beta",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "emb_alpha" in captured.out
    assert "emb_beta" in captured.out


def test_cli_main_missing_dataset_file(capsys):
    exit_code = main(["--dataset", "non_existent_dataset.json"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Error: Dataset file not found" in captured.err


@pytest.fixture
def tiny_dataset(tmp_path):
    path = tmp_path / "tiny.json"
    path.write_text(
        json.dumps(
            {
                "name": "tiny",
                "documents": [{"id": "d1", "text": "Sample text"}],
                "queries": [
                    {"id": "q1", "query": "Sample", "relevant_doc_ids": ["d1"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_cli_json_with_output_keeps_stdout_pure_json(tiny_dataset, tmp_path, capsys):
    out_file = tmp_path / "report.json"

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf", "--json"]
        + ["-o", str(out_file)]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["dataset_name"] == "tiny"
    assert "Report saved to" in captured.err
    assert out_file.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["-c", "bogus"], "Unknown chunking strategy 'bogus'"),
        (["-r", "nope"], "Unknown retrieval strategy 'nope'"),
        (["--chunk-size", "10", "--chunk-overlap", "20"], "chunk_overlap"),
    ],
)
def test_cli_invalid_strategy_options_report_an_error(
    tiny_dataset, capsys, extra, message
):
    base = ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf"]

    exit_code = main(base + extra)

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert message in captured.err
    assert captured.out == ""


def test_cli_unwritable_output_reports_an_error(tiny_dataset, tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf"]
        + ["-o", str(blocker / "report.json")]
    )

    assert exit_code == 1
    assert "Error: cannot write report" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        ["-k", "0"],
        ["-k", "1", "-3"],
        ["--chunk-size", "0"],
        ["--chunk-overlap", "-1"],
        ["--rrf-k", "0"],
    ],
)
def test_cli_rejects_non_positive_numeric_options(tiny_dataset, capsys, option):
    with pytest.raises(SystemExit) as excinfo:
        main(["-d", str(tiny_dataset)] + option)

    assert excinfo.value.code == 2
    assert "must be" in capsys.readouterr().err


def test_cli_html_writes_a_standalone_report(tiny_dataset, tmp_path, capsys):
    html_file = tmp_path / "out" / "report.html"

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf"]
        + ["--html", str(html_file)]
    )

    assert exit_code == 0
    page = html_file.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "RAGBench report: tiny" in page
    captured = capsys.readouterr()
    assert "RAGBench Evaluation Report" in captured.out  # ASCII table still printed
    assert f"HTML report saved to {html_file}" in captured.err


def test_cli_html_works_with_json_and_output(tiny_dataset, tmp_path, capsys):
    json_file, html_file = tmp_path / "r.json", tmp_path / "r.html"

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf", "--json"]
        + ["-o", str(json_file), "--html", str(html_file)]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["dataset_name"] == "tiny"
    assert json_file.exists() and html_file.exists()
    assert "Report saved to" in captured.err and "HTML report saved to" in captured.err


def test_cli_unwritable_html_reports_an_error(tiny_dataset, tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf"]
        + ["--html", str(blocker / "report.html")]
    )

    assert exit_code == 1
    assert "Error: cannot write HTML report" in capsys.readouterr().err


def test_cli_csv_writes_one_row_per_strategy(tiny_dataset, tmp_path, capsys):
    csv_file = tmp_path / "out" / "report.csv"

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "recursive", "-r", "tfidf"]
        + ["--csv", str(csv_file)]
    )

    assert exit_code == 0
    lines = csv_file.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("chunking,retrieval,reranking,embedding_model")
    assert [line.split(",")[:2] for line in lines[1:]] == [
        ["fixed", "tfidf"],
        ["recursive", "tfidf"],
    ]
    captured = capsys.readouterr()
    assert "RAGBench Evaluation Report" in captured.out
    assert f"CSV report saved to {csv_file}" in captured.err


def test_cli_refuses_csv_at_the_path_of_another_report(tiny_dataset, tmp_path, capsys):
    report = tmp_path / "report.out"

    for other in ("-o", "--html"):
        exit_code = main(
            ["-d", str(tiny_dataset), other, str(report), "--csv", str(report)]
        )

        assert exit_code == 1
        assert "CSV report path" in capsys.readouterr().err
        assert not report.exists()


@pytest.mark.parametrize("option", ["-o", "--html", "--csv"])
def test_cli_bad_output_path_fails_before_benchmarking(
    option, tiny_dataset, tmp_path, capsys, monkeypatch
):
    def fail_run(self, dataset):
        raise AssertionError("benchmark must not start")

    monkeypatch.setattr("ragbench.cli.BenchmarkRunner.run", fail_run)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    for bad in (blocker / "out" / "r.json", tmp_path):
        exit_code = main(["-d", str(tiny_dataset), option, str(bad)])

        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Error: cannot write" in captured.err
        assert captured.out == ""


def test_cli_output_in_missing_directory_is_still_created(tiny_dataset, tmp_path):
    out = tmp_path / "new" / "dir" / "report.json"

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf", "-o", str(out)]
    )

    assert exit_code == 0
    assert out.is_file()


def test_cli_warns_when_the_cross_encoder_falls_back(tiny_dataset, monkeypatch, capsys):
    module = ModuleType("sentence_transformers")
    module.CrossEncoder = MagicMock(side_effect=OSError("offline"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    code = main(
        [
            "--dataset",
            str(tiny_dataset),
            "--chunkers",
            "fixed",
            "--retrievers",
            "bm25",
            "--reranker",
            "cross-encoder",
            "--reranker-model",
            "some/model",
            "--k-values",
            "1",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "cross-encoder reranker could not be used" in captured.err
    assert "OSError: offline" in captured.err
    assert '"reranker_fallback": "OSError: offline"' in captured.out


def test_cli_does_not_warn_for_the_lexical_reranker(tiny_dataset, capsys):
    code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "bm25", "--reranker", "lexical"]
    )

    assert code == 0
    assert "Warning" not in capsys.readouterr().err


def test_cli_warns_when_the_embedding_model_falls_back(
    tiny_dataset, monkeypatch, capsys
):
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = MagicMock(side_effect=OSError("offline"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    code = main(
        [
            "--dataset",
            str(tiny_dataset),
            "--chunkers",
            "fixed",
            "--retrievers",
            "vector",
            "--vector-model",
            "some/model",
            "--k-values",
            "1",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "embedding model 'some/model' could not be loaded" in captured.err
    assert "OSError: offline" in captured.err
    assert '"embedding_fallback": "OSError: offline"' in captured.out


def test_cli_does_not_warn_without_a_requested_model(tiny_dataset, capsys):
    code = main(
        [
            "--dataset",
            str(tiny_dataset),
            "--chunkers",
            "fixed",
            "--retrievers",
            "vector",
            "--k-values",
            "1",
        ]
    )

    assert code == 0
    assert "Warning" not in capsys.readouterr().err


@pytest.mark.parametrize("option", ["-o", "--html", "--csv"])
def test_cli_refuses_report_that_is_the_dataset(
    option, tiny_dataset, capsys, monkeypatch
):
    def fail_run(self, dataset):
        raise AssertionError("benchmark must not start")

    monkeypatch.setattr("ragbench.cli.BenchmarkRunner.run", fail_run)
    before = tiny_dataset.read_text(encoding="utf-8")

    exit_code = main(["-d", str(tiny_dataset), option, str(tiny_dataset)])

    assert exit_code == 1
    assert "is the same file as the dataset" in capsys.readouterr().err
    assert tiny_dataset.read_text(encoding="utf-8") == before


def test_cli_refuses_dataset_given_by_another_spelling(tiny_dataset, tmp_path, capsys):
    (tmp_path / "sub").mkdir()
    respelled = tmp_path / "sub" / ".." / tiny_dataset.name

    exit_code = main(["-d", str(tiny_dataset), "-o", str(respelled)])

    assert exit_code == 1
    assert "is the same file as the dataset" in capsys.readouterr().err


def test_cli_refuses_both_reports_at_one_path(tiny_dataset, tmp_path, capsys):
    report = tmp_path / "report.out"

    exit_code = main(
        ["-d", str(tiny_dataset), "-o", str(report), "--html", str(report)]
    )

    assert exit_code == 1
    assert "HTML report path" in capsys.readouterr().err
    assert not report.exists()


def test_cli_repeated_k_value_reports_each_k_once(tmp_path, capsys):
    dataset_content = {
        "name": "repeated_k_ds",
        "documents": [{"id": "d1", "text": "Sample text"}],
        "queries": [{"id": "q1", "query": "Sample", "relevant_doc_ids": ["d1"]}],
    }
    ds_file = tmp_path / "repeated_k.json"
    ds_file.write_text(json.dumps(dataset_content), encoding="utf-8")

    exit_code = main(
        [
            "--dataset",
            str(ds_file),
            "--chunkers",
            "fixed",
            "--retrievers",
            "tfidf",
            "--k-values",
            "3",
            "3",
            "--json",
        ]
    )

    assert exit_code == 0
    metrics = json.loads(capsys.readouterr().out)["results"][0]["metrics"]
    assert metrics["recall_at_k"] == {"3": 1.0}
    assert metrics["hit_at_k"] == {"3": 1.0}


@pytest.mark.parametrize(
    "content", ["{not json", "[]", '{"name": "x", "documents": "oops"}']
)
def test_cli_malformed_dataset_reports_an_error(content, tmp_path, capsys):
    dataset = tmp_path / "broken.json"
    dataset.write_text(content, encoding="utf-8")

    exit_code = main(["-d", str(dataset), "-c", "fixed", "-r", "tfidf"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error loading dataset:" in captured.err
    assert captured.out == ""


def test_cli_report_write_failure_after_the_run_is_reported(
    tiny_dataset, tmp_path, capsys, monkeypatch
):
    out = tmp_path / "report.json"

    def fail_write(self, *args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr("pathlib.Path.write_text", fail_write)

    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "-r", "tfidf"] + ["-o", str(out)]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert (
        f"Error: cannot write report to {out}: No space left on device" in captured.err
    )
    assert "fixed" in captured.out  # the results table was still printed
    assert not out.exists()


def test_cli_rejects_a_query_without_relevant_doc_ids(tmp_path, capsys):
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps(
            {
                "documents": [{"id": "d1", "text": "Python is a language."}],
                "queries": [{"id": "q1", "query": "Python?"}],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["-d", str(dataset), "-c", "fixed", "-r", "tfidf"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "without relevant_doc_ids: 'q1'" in captured.err
    assert captured.out == ""


def test_cli_repeated_strategy_names_print_one_row(tiny_dataset, capsys):
    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "fixed", "fixed", "-r", "bm25", "bm25"]
        + ["--json"]
    )

    assert exit_code == 0
    assert len(json.loads(capsys.readouterr().out)["results"]) == 1


@pytest.fixture
def docs_and_queries(tmp_path):
    docs = tmp_path / "corpus"
    docs.mkdir()
    (docs / "python.md").write_text("Python is a programming language.", "utf-8")
    (docs / "rust.txt").write_text("Rust is a systems language.", "utf-8")
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps(
            [{"id": "q1", "query": "systems language", "relevant_doc_ids": ["rust"]}]
        ),
        encoding="utf-8",
    )
    return docs, queries


def test_cli_loads_a_documents_directory_with_queries(docs_and_queries, capsys):
    docs, queries = docs_and_queries

    exit_code = main(
        ["--docs-dir", str(docs), "--queries", str(queries)]
        + ["-c", "fixed", "-r", "bm25", "--json"]
    )

    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dataset_name"] == "corpus"
    assert report["num_documents"] == 2
    assert report["num_queries"] == 1
    assert report["results"][0]["metrics"]["mrr"] == 1.0


def test_cli_docs_dir_errors_exit_1(docs_and_queries, tmp_path, capsys):
    docs, queries = docs_and_queries

    missing_dir = main(
        ["--docs-dir", str(tmp_path / "nope"), "--queries", str(queries)]
    )
    missing_queries = main(["--docs-dir", str(docs), "--queries", str(tmp_path / "q")])

    assert missing_dir == 1
    assert missing_queries == 1
    assert capsys.readouterr().err.count("Error loading dataset") == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--dataset", "d.json", "--docs-dir", "docs"],
        ["--dataset", "d.json", "--queries", "q.json"],
        ["--docs-dir", "docs"],
        ["--queries", "q.json"],
        [],
    ],
)
def test_cli_requires_exactly_one_dataset_source(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        main(extra)

    assert exc.value.code == 2
    assert "--dataset" in capsys.readouterr().err


def test_cli_refuses_a_report_that_is_the_queries_file(docs_and_queries, capsys):
    docs, queries = docs_and_queries
    before = queries.read_text("utf-8")

    exit_code = main(
        ["--docs-dir", str(docs), "--queries", str(queries), "-o", str(queries)]
    )

    assert exit_code == 1
    assert "same file as the queries file" in capsys.readouterr().err
    assert queries.read_text("utf-8") == before


def test_cli_reports_the_sentence_chunker(tiny_dataset, capsys):
    exit_code = main(
        ["-d", str(tiny_dataset), "-c", "sentence", "-r", "bm25", "--json"]
    )

    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert [r["chunking_strategy"] for r in report["results"]] == ["sentence"]


def test_cli_rejects_a_dataset_without_queries(tmp_path, capsys):
    dataset = tmp_path / "empty.json"
    dataset.write_text(
        json.dumps({"documents": [{"id": "a", "text": "x"}], "queries": []}),
        encoding="utf-8",
    )

    exit_code = main(["-d", str(dataset), "-c", "fixed", "-r", "bm25"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Dataset has no queries" in captured.err
    assert captured.out == ""
