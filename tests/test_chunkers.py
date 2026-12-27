"""Tests for chunking strategies."""

import random

import pytest

from ragbench.chunkers import (
    FixedSizeChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    get_chunker,
)
from ragbench.models import Document


def test_fixed_size_chunker_basic():
    doc = Document(id="doc_1", text="abcdefghijklmnopqrstuvwxyz")
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk_document(doc)

    # 26 chars with chunk_size=10, overlap=2 (step=8):
    # chunk 0: 0-10 ("abcdefghij")
    # chunk 1: 8-18 ("ijklmnopqr")
    # chunk 2: 16-26 ("qrstuvwxyz")
    assert len(chunks) == 3
    assert chunks[0].text == "abcdefghij"
    assert chunks[0].chunk_index == 0
    assert chunks[0].doc_id == "doc_1"
    assert chunks[1].text == "ijklmnopqr"
    assert chunks[2].text == "qrstuvwxyz"


def test_fixed_size_chunker_empty():
    doc = Document(id="doc_empty", text="   ")
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk_document(doc)
    assert chunks == []


def test_chunker_invalid_parameters():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        FixedSizeChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap cannot be negative"):
        FixedSizeChunker(chunk_size=10, chunk_overlap=-1)

    with pytest.raises(ValueError, match="must be strictly less"):
        FixedSizeChunker(chunk_size=10, chunk_overlap=10)


def test_recursive_chunker_paragraphs():
    text = "Paragraph one content here.\n\nParagraph two content here.\n\nParagraph three content here."
    doc = Document(id="doc_p", text=text)
    chunker = RecursiveCharacterChunker(chunk_size=40, chunk_overlap=10)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    assert all(c.doc_id == "doc_p" for c in chunks)
    assert "Paragraph one" in chunks[0].text


def test_recursive_chunker_fallback_to_sentence():
    text = "Sentence one. Sentence two is longer. Sentence three is here."
    doc = Document(id="doc_s", text=text)
    chunker = RecursiveCharacterChunker(chunk_size=30, chunk_overlap=5)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 2


def test_recursive_chunker_keeps_sentence_terminators():
    text = "First sentence here. Second one now? Third! Fourth stays."
    doc = Document(id="doc_t", text=text)
    chunks = RecursiveCharacterChunker(chunk_size=25, chunk_overlap=0).chunk_document(
        doc
    )

    assert [c.text for c in chunks] == [
        "First sentence here.",
        "Second one now?",
        "Third! Fourth stays.",
    ]
    assert all(len(c.text) <= 25 for c in chunks)


def test_recursive_chunker_separator_only_text_is_not_lost():
    doc = Document(id="doc_q", text="? ")
    chunks = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=0).chunk_document(
        doc
    )

    assert [c.text for c in chunks] == ["?"]


def test_chunk_documents_batch():
    docs = [
        Document(id="d1", text="Short text 1"),
        Document(id="d2", text="Short text 2"),
    ]
    chunker = get_chunker("fixed", chunk_size=50, chunk_overlap=10)
    chunks = chunker.chunk_documents(docs)

    assert len(chunks) == 2
    assert chunks[0].doc_id == "d1"
    assert chunks[1].doc_id == "d2"


def test_get_chunker_factory():
    c_fixed = get_chunker("fixed")
    assert isinstance(c_fixed, FixedSizeChunker)

    c_rec = get_chunker("recursive")
    assert isinstance(c_rec, RecursiveCharacterChunker)

    c_sent = get_chunker(" Sentence ", chunk_size=120, chunk_overlap=10)
    assert isinstance(c_sent, SentenceChunker)
    assert (c_sent.chunk_size, c_sent.chunk_overlap) == (120, 10)

    with pytest.raises(ValueError, match="Unknown chunking strategy.*'sentence'"):
        get_chunker("unknown_strategy")


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"), [(28, 17), (30, 25), (40, 10), (20, 19)]
)
def test_recursive_chunks_never_exceed_chunk_size(chunk_size, chunk_overlap):
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    text = " ".join(words[i % len(words)] + str(i) for i in range(60))
    text += "\n\n" + " ".join(reversed(text.split()))
    chunker = RecursiveCharacterChunker(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert chunks
    assert max(len(c.text) for c in chunks) <= chunk_size
    covered = " ".join(c.text for c in chunks)
    assert all(word in covered for word in text.split())


def test_fixed_size_chunker_offsets_match_chunk_text():
    text = "   hello world   foo bar baz\n\n  qux  "
    doc = Document(id="doc_1", text=text)
    chunks = FixedSizeChunker(chunk_size=10, chunk_overlap=2).chunk_document(doc)

    assert chunks
    for chunk in chunks:
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert text[start:end] == chunk.text


def test_fixed_size_chunker_offsets_for_leading_whitespace():
    doc = Document(id="doc_1", text="      abc")
    chunks = FixedSizeChunker(chunk_size=10, chunk_overlap=2).chunk_document(doc)

    assert [c.text for c in chunks] == ["abc"]
    assert chunks[0].metadata["start_char"] == 6
    assert chunks[0].metadata["end_char"] == 9


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"), [(30, 0), (30, 10), (60, 20), (25, 24)]
)
def test_recursive_chunker_offsets_match_chunk_text(chunk_size, chunk_overlap):
    text = (
        "First paragraph. It has two sentences.\n\n"
        "Second paragraph is a little longer, with more words in it.\n"
        "A line break follows. Then the end!"
    )
    chunker = RecursiveCharacterChunker(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert chunks
    for chunk in chunks:
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert text[start:end] == chunk.text
    starts = [c.metadata["start_char"] for c in chunks]
    assert starts == sorted(starts)


def test_recursive_chunker_offsets_handle_repeated_text():
    text = "same words here\n\nsame words here\n\nsame words here"
    chunker = RecursiveCharacterChunker(chunk_size=20, chunk_overlap=0)

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert [c.metadata["start_char"] for c in chunks] == [0, 17, 34]
    assert all(
        text[c.metadata["start_char"] : c.metadata["end_char"]] == c.text
        for c in chunks
    )


@pytest.mark.parametrize(
    "text",
    [
        "alpha  beta  gamma  delta  epsilon  zeta",
        "First paragraph.\n\n\nSecond paragraph.\n\n\n\nThird paragraph.",
        "One sentence.  Another sentence.  A third sentence here.",
        "  leading and   internal\t\tgaps   in words  ",
    ],
)
def test_recursive_chunker_offsets_hold_with_repeated_whitespace(text):
    chunker = RecursiveCharacterChunker(chunk_size=20, chunk_overlap=5)

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert chunks
    for chunk in chunks:
        assert "start_char" in chunk.metadata
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert text[start:end] == chunk.text


def test_recursive_chunker_offsets_do_not_point_into_previous_chunk():
    # Without overlap, the second chunk "b" also occurs inside the first one.
    text = "cccbb"
    chunker = RecursiveCharacterChunker(chunk_size=4, chunk_overlap=0)

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert [c.text for c in chunks] == ["cccb", "b"]
    spans = [(c.metadata["start_char"], c.metadata["end_char"]) for c in chunks]
    assert spans == [(0, 4), (4, 5)]


@pytest.mark.parametrize("chunk_size", [4, 7, 10, 15, 20])
def test_recursive_chunker_without_overlap_has_disjoint_ordered_spans(chunk_size):
    text = (
        "accca\neeeeeeecccaeeeeeeecccbb\nax. eeeeeee bbx. bbx. \n"
        "eeeeeee aa\n\na a a. a a a\n\nbb bb bb"
    )
    chunker = RecursiveCharacterChunker(chunk_size=chunk_size, chunk_overlap=0)

    chunks = chunker.chunk_document(Document(id="d", text=text))

    previous_end = 0
    for chunk in chunks:
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert start >= previous_end
        previous_end = end


def test_recursive_hard_split_does_not_emit_a_duplicate_tail_chunk():
    chunker = RecursiveCharacterChunker(
        chunk_size=8, chunk_overlap=4, separators=["\n"]
    )

    pieces = chunker._split_text("abcdefghijkl\nzz", ["\n"])

    assert pieces == ["abcdefgh", "efghijkl", "zz"]


@pytest.mark.parametrize("length", range(8, 40))
@pytest.mark.parametrize(("chunk_size", "chunk_overlap"), [(8, 4), (8, 0), (6, 5)])
def test_recursive_hard_split_chunks_are_not_contained_in_each_other(
    length, chunk_size, chunk_overlap
):
    text = "".join(chr(ord("a") + i % 26) for i in range(length)) + "\n#"
    chunker = RecursiveCharacterChunker(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n"]
    )

    chunks = chunker.chunk_document(Document(id="d", text=text))

    spans = [(c.metadata["start_char"], c.metadata["end_char"]) for c in chunks]
    for previous, following in zip(spans, spans[1:], strict=False):
        assert following[1] > previous[1], f"chunk {following} adds no text"
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)


def test_recursive_chunks_stay_within_chunk_size_on_whitespace_runs():
    chunker = RecursiveCharacterChunker(chunk_size=5, chunk_overlap=1)
    text = "be   xx\n"

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert [c.text for c in chunks] == ["be", "xx"]
    assert [(c.metadata["start_char"], c.metadata["end_char"]) for c in chunks] == [
        (0, 2),
        (5, 7),
    ]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert [c.id for c in chunks] == ["d_chunk_0", "d_chunk_1"]


def test_recursive_chunks_stay_within_chunk_size_on_random_text():
    rng = random.Random(7)
    pieces = ["alpha", "be", "gamma.", "Ünal?", "x" * 17, "\n", "\n\n", " "]
    for _ in range(300):
        text = "".join(
            rng.choice(pieces) + rng.choice([" ", "", "  ", "\n"])
            for _ in range(rng.randint(1, 40))
        )
        chunk_size = rng.randint(2, 40)
        chunk_overlap = rng.randint(0, chunk_size - 1)
        chunker = RecursiveCharacterChunker(chunk_size, chunk_overlap)

        chunks = chunker.chunk_document(Document(id="d", text=text))

        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        for chunk in chunks:
            assert len(chunk.text) <= chunk_size, (text, chunk_size, chunk_overlap)
            if "start_char" in chunk.metadata:
                span = slice(chunk.metadata["start_char"], chunk.metadata["end_char"])
                assert text[span] == chunk.text
        kept = "".join("".join(c.text.split()) for c in chunks)
        assert len("".join(text.split())) <= len(kept)


def test_recursive_does_not_repeat_overlap_after_trailing_whitespace():
    chunker = RecursiveCharacterChunker(chunk_size=8, chunk_overlap=6)

    chunks = chunker.chunk_document(Document(id="d", text="\n  \nalpha\n "))

    assert [(c.text, c.metadata["start_char"]) for c in chunks] == [("alpha", 4)]


def test_recursive_chunk_offsets_use_earliest_whitespace_tolerant_match():
    # "xxxxx be" (one space) also occurs exactly later in the text, but the first
    # chunk is the earlier span with three spaces.
    text = "xxxxx   be alphaxxxxx begamma. "
    chunker = RecursiveCharacterChunker(chunk_size=11, chunk_overlap=9)

    chunks = chunker.chunk_document(Document(id="d", text=text))

    assert [(c.text, c.metadata["start_char"]) for c in chunks] == [
        ("xxxxx   be", 0),
        ("alphaxxxxx", 11),
        ("begamma.", 22),
    ]


def test_recursive_chunks_of_small_random_text_all_have_offsets():
    rng = random.Random(3)
    pieces = ["alpha", "be", "gamma.", "Ünal?", "xxxx", "\n", " "]
    for _ in range(500):
        text = "".join(
            rng.choice(pieces) + rng.choice([" ", "", "\n"])
            for _ in range(rng.randint(1, 10))
        )
        chunk_size = rng.randint(2, 25)
        chunk_overlap = rng.randint(0, chunk_size - 1)
        chunker = RecursiveCharacterChunker(chunk_size, chunk_overlap)

        chunks = chunker.chunk_document(Document(id="d", text=text))

        for chunk in chunks:
            span = slice(chunk.metadata["start_char"], chunk.metadata["end_char"])
            assert text[span] == chunk.text, (text, chunk_size, chunk_overlap)


def _sentence_doc(text: str) -> Document:
    return Document(id="d", text=text)


def test_sentence_chunker_packs_whole_sentences():
    text = "Alpha one. Beta two. Gamma three. Delta four."
    chunks = SentenceChunker(chunk_size=22, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert [c.text for c in chunks] == [
        "Alpha one. Beta two.",
        "Gamma three.",
        "Delta four.",
    ]
    assert all(len(c.text) <= 22 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert chunks[0].id == "d_chunk_0"


def test_sentence_chunker_offsets_match_source():
    text = "First one.\n\nSecond  one?  Third one!\nFourth."
    chunks = SentenceChunker(chunk_size=25, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert len(chunks) > 1
    for chunk in chunks:
        start, end = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert text[start:end] == chunk.text
        assert chunk.metadata["chunker"] == "sentence"


def test_sentence_chunker_overlap_repeats_trailing_sentences():
    text = "One aa. Two bb. Three cc. Four dd."
    chunks = SentenceChunker(chunk_size=23, chunk_overlap=9).chunk_document(
        _sentence_doc(text)
    )
    assert [c.text for c in chunks] == [
        "One aa. Two bb.",
        "Two bb. Three cc.",
        "Three cc. Four dd.",
    ]


def test_sentence_chunker_overlap_never_stalls_or_repeats_only_overlap():
    text = "Short one. " + "word " * 12 + "end."
    chunks = SentenceChunker(chunk_size=30, chunk_overlap=29).chunk_document(
        _sentence_doc(text)
    )
    texts = [c.text for c in chunks]
    assert texts[0] == "Short one."
    assert all(len(t) <= 30 for t in texts)
    starts = [c.metadata["start_char"] for c in chunks]
    ends = [c.metadata["end_char"] for c in chunks]
    assert starts == sorted(set(starts))
    assert ends == sorted(set(ends))
    assert ends[-1] == len(text)


def test_sentence_chunker_cuts_a_long_sentence_at_whitespace():
    text = " ".join(["word"] * 20) + "."
    chunks = SentenceChunker(chunk_size=24, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert len(chunks) > 1
    assert all(len(c.text) <= 24 for c in chunks)
    assert " ".join(c.text for c in chunks) == text


def test_sentence_chunker_hard_cuts_text_without_whitespace():
    chunks = SentenceChunker(chunk_size=10, chunk_overlap=0).chunk_document(
        _sentence_doc("x" * 25)
    )
    assert [len(c.text) for c in chunks] == [10, 10, 5]


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Ali geldi. Sonra gitti.",
        "Elma, armut vb. meyveler aldı. Sonra gitti.",
        "Prof. Dr. Ayşe geldi. Sonra gitti.",
        "J. Smith came. Then left.",
        "Tools, e.g. pytest, help. Then left.",
    ],
)
def test_sentence_chunker_keeps_abbreviations_inside_a_sentence(text):
    chunks = SentenceChunker(chunk_size=len(text), chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert len(chunks) == 1
    narrow = SentenceChunker(chunk_size=30, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert all(
        not c.text.endswith(("Dr.", "vb.", "Prof.", "J.", "e.g.")) for c in narrow
    )


def test_sentence_chunker_splits_on_question_exclamation_and_ellipsis():
    text = "Neden? Çünkü! Belki… Tamam."
    chunks = SentenceChunker(chunk_size=8, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert [c.text for c in chunks] == ["Neden?", "Çünkü!", "Belki…", "Tamam."]


def test_sentence_chunker_handles_closing_quotes_and_missing_final_period():
    text = 'He said "stop." Then left without a period'
    chunks = SentenceChunker(chunk_size=20, chunk_overlap=0).chunk_document(
        _sentence_doc(text)
    )
    assert chunks[0].text == 'He said "stop."'
    assert chunks[-1].text.endswith("period")


def test_sentence_chunker_empty_text_has_no_chunks():
    assert SentenceChunker().chunk_document(_sentence_doc("  \n ")) == []


def test_sentence_chunker_validates_sizes():
    with pytest.raises(ValueError):
        SentenceChunker(chunk_size=10, chunk_overlap=10)


@pytest.mark.parametrize(
    "text", ["  abcdefgh", "\n\n  abc defgh ijk", "   Hi. Yo.", "  \t\n "]
)
def test_sentence_chunker_never_emits_a_blank_chunk_for_leading_whitespace(text):
    document = _sentence_doc(text)
    chunks = SentenceChunker(chunk_size=5, chunk_overlap=2).chunk_document(document)

    assert all(chunk.text.strip() for chunk in chunks)
    assert all(not chunk.text[0].isspace() for chunk in chunks)


def test_sentence_chunker_starts_the_first_chunk_at_the_first_character():
    document = _sentence_doc("  abcdefgh")
    chunks = SentenceChunker(chunk_size=5, chunk_overlap=2).chunk_document(document)

    assert [chunk.text for chunk in chunks] == ["abcde", "fgh"]
    assert chunks[0].metadata["start_char"] == 2
