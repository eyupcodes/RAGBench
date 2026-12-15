"""Tests for retrieval strategies."""

import math
import sys
import types
from types import ModuleType
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from ragbench.models import Chunk
from ragbench.retrievers import (
    BM25Retriever,
    HybridRetriever,
    PurePythonBM25,
    TFIDFVectorRetriever,
    VectorRetriever,
    get_retriever,
)


@pytest.fixture
def sample_chunks():
    return [
        Chunk(
            id="doc_py_0",
            doc_id="doc_py",
            text="Python is a widely used high-level programming language known for readability.",
            chunk_index=0,
        ),
        Chunk(
            id="doc_rust_0",
            doc_id="doc_rust",
            text="Rust is a systems language emphasizing memory safety and thread concurrency without garbage collection.",
            chunk_index=0,
        ),
        Chunk(
            id="doc_db_0",
            doc_id="doc_db",
            text="PostgreSQL is an open-source relational database management system emphasizing extensibility and SQL compliance.",
            chunk_index=0,
        ),
    ]


def test_pure_python_bm25_scoring():
    corpus = [
        ["python", "programming", "language"],
        ["rust", "memory", "safety"],
        ["postgresql", "relational", "database"],
    ]
    bm25 = PurePythonBM25(corpus)
    scores = bm25.get_scores(["memory", "safety"])
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


@pytest.mark.parametrize(
    ("query_tokens", "expected_scores"),
    [
        (["rare"], [math.log(8 / 3) * 10 / 7, 0.0, 0.0]),
        (
            ["common"],
            [0.0, math.log(8 / 5) * 40 / 49, math.log(8 / 5) * 40 / 31],
        ),
        (
            ["rare", "common"],
            [
                math.log(8 / 3) * 10 / 7,
                math.log(8 / 5) * 40 / 49,
                math.log(8 / 5) * 40 / 31,
            ],
        ),
        (
            ["common", "common"],
            [0.0, math.log(8 / 5) * 80 / 49, math.log(8 / 5) * 80 / 31],
        ),
        (["missing"], [0.0, 0.0, 0.0]),
        ([], [0.0, 0.0, 0.0]),
    ],
)
def test_pure_python_bm25_scores_match_okapi_formula(query_tokens, expected_scores):
    corpus = [["rare", "rare"], ["common", "filler", "filler"], ["common"]]
    # Average length is 2; rare/common IDFs are log(8/3) and log(8/5).
    # With k1=1.5, b=0.75, TF/length factors are 10/7, 40/49 and 40/31.
    bm25 = PurePythonBM25(corpus)

    assert bm25.get_scores(query_tokens) == pytest.approx(expected_scores)


def test_bm25_retriever_scores_with_the_okapi_formula():
    chunks = [
        Chunk(id="c1", doc_id="d1", text="python", chunk_index=0),
        Chunk(id="c2", doc_id="d2", text="rust rust", chunk_index=0),
        Chunk(id="c3", doc_id="d3", text="sql sql sql", chunk_index=0),
    ]

    results = BM25Retriever(chunks).retrieve("rust", top_k=1)

    assert [r.chunk.id for r in results] == ["c2"]
    assert results[0].score == pytest.approx(math.log(8 / 3) * 10 / 7)
    assert results[0].rank == 1


def test_bm25_retriever_finds_a_term_present_in_half_of_the_chunks():
    # BM25Okapi gives such a term an IDF of 0 and would drop the match.
    chunks = [
        Chunk(id="a", doc_id="a", text="hello world foo", chunk_index=0),
        Chunk(id="b", doc_id="b", text="bar baz", chunk_index=0),
    ]

    results = BM25Retriever(chunks).retrieve("hello", top_k=2)

    assert [r.chunk.id for r in results] == ["a"]
    assert results[0].score > 0.0


def test_bm25_retriever_ignores_an_installed_rank_bm25(monkeypatch):
    class Poisoned:
        def __init__(self, *args, **kwargs):
            raise AssertionError("rank_bm25 must not be used")

    fake = types.ModuleType("rank_bm25")
    fake.BM25Okapi = Poisoned
    monkeypatch.setitem(sys.modules, "rank_bm25", fake)
    chunks = [Chunk(id="a", doc_id="a", text="hello", chunk_index=0)]

    assert [r.chunk.id for r in BM25Retriever(chunks).retrieve("hello")] == ["a"]


def test_bm25_retriever(sample_chunks):
    retriever = BM25Retriever(chunks=sample_chunks)
    results = retriever.retrieve("memory safety in systems programming", top_k=2)

    assert len(results) >= 1
    assert results[0].chunk.doc_id == "doc_rust"
    assert results[0].rank == 1
    assert results[0].score > 0.0


def test_tfidf_vector_retriever(sample_chunks):
    retriever = TFIDFVectorRetriever(chunks=sample_chunks)
    results = retriever.retrieve("relational database SQL", top_k=2)

    assert len(results) >= 1
    assert results[0].chunk.doc_id == "doc_db"
    assert results[0].score > 0.0


def test_vector_retriever_fallback(sample_chunks):
    retriever = VectorRetriever(chunks=sample_chunks)
    results = retriever.retrieve("Python readability", top_k=2)

    assert len(results) >= 1
    assert results[0].chunk.doc_id == "doc_py"


@pytest.mark.parametrize(
    ("top_k", "expected_indices", "expected_scores"),
    [
        (1, [1], [1.0]),
        (2, [1, 2], [1.0, 0.8]),
        (5, [1, 2, 0], [1.0, 0.8, 0.0]),
    ],
)
def test_vector_retriever_dense_ranking(
    monkeypatch, sample_chunks, top_k, expected_indices, expected_scores
):
    mock_model = MagicMock()
    mock_model.encode.side_effect = [
        np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]),
        np.array([[0.0, 1.0]]),
    ]
    constructor = MagicMock(return_value=mock_model)
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = constructor
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    retriever = VectorRetriever(chunks=sample_chunks, model_name="test-embedding")
    results = retriever.retrieve("semantic query", top_k=top_k)

    constructor.assert_called_once_with("test-embedding")
    assert mock_model.encode.call_args_list == [
        call([chunk.text for chunk in sample_chunks], normalize_embeddings=True),
        call(["semantic query"], normalize_embeddings=True),
    ]
    assert [r.chunk.id for r in results] == [
        sample_chunks[i].id for i in expected_indices
    ]
    assert [r.score for r in results] == pytest.approx(expected_scores)
    assert [r.rank for r in results] == list(range(1, len(expected_indices) + 1))


def test_retriever_empty_query(sample_chunks):
    retriever = BM25Retriever(chunks=sample_chunks)
    results = retriever.retrieve("   ", top_k=5)
    assert results == []


def test_retriever_empty_chunks():
    retriever = BM25Retriever(chunks=[])
    results = retriever.retrieve("query", top_k=5)
    assert results == []


def test_get_retriever_factory(sample_chunks):
    r_bm25 = get_retriever("bm25", chunks=sample_chunks)
    assert isinstance(r_bm25, BM25Retriever)

    r_vec = get_retriever("vector", chunks=sample_chunks)
    assert isinstance(r_vec, VectorRetriever)

    r_tfidf = get_retriever("tfidf", chunks=sample_chunks)
    assert isinstance(r_tfidf, TFIDFVectorRetriever)

    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        get_retriever("non_existent_retriever", chunks=sample_chunks)


def test_hybrid_retriever_basic(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks)
    results = retriever.retrieve("memory safety", top_k=2)
    assert len(results) >= 1
    assert results[0].chunk.doc_id == "doc_rust"
    assert results[0].score > 0.0


@pytest.mark.parametrize(
    ("top_k", "expected_ids", "expected_scores"),
    [
        (1, ["a"], [0.7]),
        (2, ["a", "d"], [0.7, 0.7]),
        (10, ["a", "d", "b", "c"], [0.7, 0.7, 7 / 12, 7 / 12]),
    ],
)
def test_hybrid_retriever_breaks_score_ties_by_chunk_id(
    monkeypatch, top_k, expected_ids, expected_scores
):
    chunks = [
        Chunk(id=cid, doc_id=cid, text="candidate", chunk_index=0)
        for cid in ["d", "c", "b", "a", "unmatched"]
    ]
    # Opposing rankings tie a/d at 1/2 + 1/5 and b/c at 1/3 + 1/4.
    monkeypatch.setattr(
        BM25Retriever,
        "_search",
        lambda self, query, top_k: [(chunks[i], 1.0) for i in [0, 1, 2, 3]],
    )
    monkeypatch.setattr(
        TFIDFVectorRetriever,
        "_search",
        lambda self, query, top_k: [(chunks[i], 1.0) for i in [3, 2, 1, 0]],
    )

    results = HybridRetriever(chunks, rrf_k=1).retrieve("query", top_k=top_k)

    assert [r.chunk.id for r in results] == expected_ids
    assert [r.score for r in results] == pytest.approx(expected_scores)
    assert [r.rank for r in results] == list(range(1, len(expected_ids) + 1))


def test_hybrid_retriever_empty_chunks():
    retriever = HybridRetriever(chunks=[])
    assert retriever.retrieve("query", top_k=5) == []


def test_hybrid_retriever_empty_query(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks)
    assert retriever.retrieve("   ", top_k=5) == []


def test_hybrid_retriever_custom_rrf_k(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks, rrf_k=30)
    assert retriever.rrf_k == 30
    results = retriever.retrieve("Python programming", top_k=1)
    assert len(results) == 1


def test_get_retriever_hybrid_factory(sample_chunks):
    r_hybrid = get_retriever("hybrid", chunks=sample_chunks)
    assert isinstance(r_hybrid, HybridRetriever)
    r_rrf = get_retriever("rrf", chunks=sample_chunks, rrf_k=30)
    assert isinstance(r_rrf, HybridRetriever)
    assert r_rrf.rrf_k == 30
    r_alias = get_retriever("hybrid_rrf", chunks=sample_chunks)
    assert isinstance(r_alias, HybridRetriever)


def test_get_retriever_vector_model_syntax(sample_chunks):
    r_vec = get_retriever("vector:custom-MiniLM-L6", chunks=sample_chunks)
    assert isinstance(r_vec, VectorRetriever)
    assert r_vec.model_name == "custom-MiniLM-L6"

    r_dense = get_retriever("dense:bge-Small-EN", chunks=sample_chunks)
    assert isinstance(r_dense, VectorRetriever)
    assert r_dense.model_name == "bge-Small-EN"


def test_vector_retriever_records_why_the_model_was_not_used(
    monkeypatch, sample_chunks
):
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = MagicMock(side_effect=OSError("no such model"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    retriever = VectorRetriever(chunks=sample_chunks, model_name="missing-model")

    assert retriever.fallback_reason == "OSError: no such model"
    assert retriever.retrieve("Python readability", top_k=1)


def test_vector_retriever_without_model_has_no_fallback_reason(sample_chunks):
    assert VectorRetriever(chunks=sample_chunks).fallback_reason is None
