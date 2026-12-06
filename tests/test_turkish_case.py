"""The Turkish dotted capital İ must not split words or break matching."""

import pytest

from ragbench.metrics import ExactMatchAnswerEvaluator, TokenOverlapAnswerEvaluator
from ragbench.models import Chunk, RetrievalResult
from ragbench.rerankers import LexicalReranker
from ragbench.retrievers import BM25Retriever, _tokenize
from ragbench.text import fold_case


def test_fold_case_drops_the_dot_left_by_casefold():
    assert fold_case("İSTANBUL") == fold_case("istanbul") == "istanbul"


def test_fold_case_keeps_other_combining_marks():
    assert fold_case("é") == "é"


def test_tokenize_does_not_split_dotted_capital_i():
    assert _tokenize("İstanbul'da İZMİR") == ["istanbul", "da", "izmir"]


def test_bm25_matches_across_dotted_and_plain_i():
    chunks = [
        Chunk(id="c1", doc_id="d1", text="Istanbul is large", chunk_index=0),
        Chunk(id="c2", doc_id="d2", text="Ankara is the capital", chunk_index=0),
        Chunk(id="c3", doc_id="d3", text="Izmir has a harbour", chunk_index=0),
        Chunk(id="c4", doc_id="d4", text="Bursa is green", chunk_index=0),
    ]
    results = BM25Retriever(chunks).retrieve("İstanbul", top_k=1)
    assert results[0].chunk.id == "c1"


def test_lexical_reranker_matches_across_dotted_and_plain_i():
    candidates = [
        RetrievalResult(
            chunk=Chunk(id="c1", doc_id="d1", text="Ankara capital", chunk_index=0),
            score=0.9,
            rank=1,
        ),
        RetrievalResult(
            chunk=Chunk(id="c2", doc_id="d2", text="istanbul city", chunk_index=0),
            score=0.1,
            rank=2,
        ),
    ]
    results = LexicalReranker().rerank("İSTANBUL", candidates)
    assert results[0].chunk.id == "c2"


@pytest.mark.parametrize(
    "evaluator", [ExactMatchAnswerEvaluator, TokenOverlapAnswerEvaluator]
)
def test_answer_evaluators_ignore_dotted_capital_i(evaluator):
    assert evaluator().evaluate("İSTANBUL", "istanbul") == 1.0


def test_fold_case_folds_dotless_i():
    assert fold_case("ISPARTA") == fold_case("ısparta") == "isparta"


def test_tokenize_matches_dotless_and_capital_i():
    assert _tokenize("ISPARTA ılık") == _tokenize("ısparta ILIK")


def test_bm25_matches_dotless_i_query_against_capital_i_text():
    chunks = [
        Chunk(id="c1", doc_id="d1", text="ISPARTA gülü ılık hava", chunk_index=0),
        Chunk(id="c2", doc_id="d2", text="Ankara is the capital", chunk_index=0),
        Chunk(id="c3", doc_id="d3", text="Bursa is green", chunk_index=0),
        Chunk(id="c4", doc_id="d4", text="Konya has wheat", chunk_index=0),
    ]
    results = BM25Retriever(chunks).retrieve("ısparta", top_k=1)
    assert results[0].chunk.id == "c1"


@pytest.mark.parametrize(
    "evaluator", [ExactMatchAnswerEvaluator, TokenOverlapAnswerEvaluator]
)
def test_answer_evaluators_ignore_dotless_i(evaluator):
    assert evaluator().evaluate("ısparta", "ISPARTA") == 1.0
